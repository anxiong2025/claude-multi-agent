# 多 Agent 协调模式：原理与实践

本文档基于 Anthropic 官方博文整理，结合 `claude-multi-agent` 框架的实现，介绍三种核心多 Agent 协调模式。

> 参考来源：
> - [Building multi-agent systems: When and how to use them](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
> - [Multi-agent coordination patterns: Five approaches and when to use them](https://claude.com/blog/multi-agent-coordination-patterns)

---

## 什么时候需要多 Agent

Anthropic 的建议很明确：**先用单 Agent**。多 Agent 引入了额外的协调开销（通常 3-10 倍的 token 消耗），只在以下三种情况下才值得：

1. **上下文污染** — 一个子任务产生的大量信息污染了另一个子任务的推理质量
2. **并行加速** — 任务可以拆成独立的部分同时执行
3. **专业化** — 不同任务需要不同的工具集、系统提示或领域知识

如果你的场景不命中这三条，单 Agent + 好的 prompt 几乎总是更好的选择。

---

## 架构总览

```
claude-multi-agent 框架架构
============================

┌─────────────────────────────────────────────────────────┐
│                      用户代码                            │
│                                                         │
│   pipeline = GeneratorVerifier(generator, verifier, …)  │
│   result = await pipeline.run("写个排序函数")             │
└──────────────────────┬──────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   ┌────────────┐ ┌─────────┐ ┌──────────────┐
   │ Generator  │ │Orchest- │ │ Shared State │  ← 三种协调模式
   │ Verifier   │ │rator   │ │   Pattern    │
   └─────┬──────┘ └────┬────┘ └──────┬───────┘
         │              │             │
         │    组合（不是继承）          │
         ▼              ▼             ▼
   ┌──────────────────────────────────────────┐
   │              Agent (基础单元)              │
   │                                          │
   │  config: AgentConfig (name, model, …)    │
   │  tools:  dict[str, Tool]                 │
   │  client: AsyncAnthropic                  │
   │                                          │
   │  run() → 调用 API → 处理工具 → 循环       │
   └──────────────────┬───────────────────────┘
                      │
                      ▼
   ┌──────────────────────────────────────────┐
   │          Anthropic Claude API             │
   │      (claude-sonnet / claude-opus)        │
   └──────────────────────────────────────────┘
```

核心设计原则：**Agent 是组合单元，不是基类**。三种模式类组合 Agent，而不是继承它。每个 Agent 都有自己独立的上下文窗口、工具集和系统提示。

---

## 模式一：Generator-Verifier（生成-验证）

### 原理

这是最简单也是部署最广泛的多 Agent 模式。一个 Agent 生成输出，另一个 Agent 根据明确的标准验证它。验证不通过就带着反馈重新生成，直到通过或达到最大迭代次数。

```
          任务
           │
           ▼
     ┌───────────┐
     │  生成器    │ ◄─── 反馈（具体说明哪些标准未通过）
     │ Generator  │      │
     └─────┬─────┘      │
           │ 输出         │
           ▼             │
     ┌───────────┐      │
     │  验证器    │ ────┘  不通过
     │ Verifier   │
     └─────┬─────┘
           │ 通过
           ▼
         结果
```

### 关键概念：早期胜利问题

Anthropic 在博文中特别强调了这一点：如果验证器只被告知"检查输出是否好"而没有具体标准，它会橡皮图章式地放行生成器的输出，造成质量控制的假象。

框架通过 `VerificationCriterion` 强制要求定义具体标准：

```python
criteria = [
    VerificationCriterion(
        name="correctness",
        description="代码对所有测试用例产生正确输出",
    ),
    VerificationCriterion(
        name="edge_cases",
        description="代码处理边界情况（空输入、零、负数）",
        check_type="score",
        threshold=0.7,  # 评分制，0.7 以上通过
    ),
]
```

验证器会被要求逐条评估每个标准，输出结构化的 JSON 结果。未通过的标准会被具体列出，作为反馈发送给生成器。

### 完整示例：代码生成 + 测试验证

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, Tool, GeneratorVerifier, VerificationCriterion,
)

# 验证器的工具：执行 Python 代码
run_python_tool = Tool(
    lambda code: __import__("subprocess").run(
        ["python3", "-c", code], capture_output=True, text=True, timeout=10
    ).stdout,
    name="run_python",
    description="执行 Python 代码并返回输出",
)

generator = Agent(AgentConfig(
    name="code_gen",
    system_prompt="你是 Python 专家，只输出代码，不输出解释。",
))

verifier = Agent(
    AgentConfig(
        name="test_verifier",
        system_prompt="你通过编写和运行测试来验证代码。必须使用 run_python 工具。",
    ),
    tools=[run_python_tool],
)

pipeline = GeneratorVerifier(
    generator, verifier,
    criteria=[
        VerificationCriterion(name="correctness", description="代码正确"),
        VerificationCriterion(name="no_errors", description="无异常"),
    ],
    max_iterations=3,       # 最多重试 3 次
    fallback="best_effort", # 耗尽次数后返回最佳结果
)

async def main():
    result = await pipeline.run("用埃拉托色尼筛法求 N 以内的素数")
    print(f"通过: {result.accepted}, 迭代: {result.iterations}")
    print(result.output)

asyncio.run(main())
```

### 适用场景

- 代码生成（一个写代码，一个跑测试）
- 事实核查
- 合规检查
- 任何"错误输出的代价高于多一次生成"的场景

### 不适用

- 评估和生成一样难的创意性任务
- 验证标准无法具体化的场景

---

## 模式二：Orchestrator-Subagent（编排-子 Agent）

### 原理

一个领导者 Agent 负责任务分解和结果综合，多个专业子 Agent 负责具体执行。每个子 Agent 有自己独立的上下文窗口。

```
            任务
             │
             ▼
      ┌─────────────┐
      │   编排器      │  ← 分析任务，制定计划
      │ Orchestrator  │
      └──────┬──────┘
             │ 派发子任务
     ┌───────┼───────┐
     ▼       ▼       ▼
  ┌──────┐┌──────┐┌──────┐
  │安全   ││性能   ││可维护 │  ← 各自独立的上下文
  │审查   ││审查   ││性审查 │
  └──┬───┘└──┬───┘└──┬───┘
     │       │       │
     └───────┼───────┘
             │ 汇报结果
             ▼
      ┌─────────────┐
      │   编排器      │  ← 综合所有结果
      │  (综合阶段)   │
      └──────┬──────┘
             ▼
           结果
```

### 三阶段执行

框架的 `Orchestrator` 将执行分为三个阶段：

1. **规划** — 编排器分析任务，决定调用哪些子 Agent，输出 JSON 格式的任务分配
2. **并行派发** — 通过 `asyncio.gather` 同时执行所有子 Agent，可用 `max_parallel` 限制并发数
3. **综合** — 编排器读取所有子 Agent 的结果，生成统一的最终输出

### 完整示例：多维度代码审查

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, Orchestrator, SubagentSpec,
)

orchestrator_agent = Agent(AgentConfig(
    name="review_lead",
    system_prompt="你是代码审查负责人，将审查任务分解派发给专家。",
))

subagents = [
    SubagentSpec(
        name="security",
        agent=Agent(AgentConfig(
            name="security",
            system_prompt="你是安全专家，关注注入漏洞、认证问题、数据泄露。",
        )),
        description="审查安全漏洞",
    ),
    SubagentSpec(
        name="performance",
        agent=Agent(AgentConfig(
            name="performance",
            system_prompt="你是性能工程师，关注算法复杂度、内存、I/O。",
        )),
        description="审查性能问题",
    ),
]

review = Orchestrator(orchestrator_agent, subagents, max_parallel=2)

async def main():
    result = await review.run("审查这段代码：\n\n```python\n...\n```")
    print(result.output)

asyncio.run(main())
```

### 关键设计原则：按上下文分解，不按工作类型分解

Anthropic 在博文中重点强调了这一点：

**错误做法（按工作类型分）**：一个 Agent 写功能、一个写测试、一个审查代码。每次交接都丢失上下文，Agent 之间像在玩传话游戏。

**正确做法（按上下文分）**：处理某个功能的 Agent 也应该处理它的测试，因为它已经拥有了必要的上下文。只有在上下文可以真正隔离的时候才拆分。

好的分解边界：
- 独立的研究路径（亚洲市场 vs 欧洲市场）
- 有清晰接口的独立组件
- 黑盒式验证（只需运行测试、不需实现上下文）

坏的分解边界：
- 同一工作的先后阶段（规划→实现→测试）
- 紧耦合的组件
- 需要频繁共享状态的工作

### 适用场景

- 任务分解清晰、子任务有限的场景
- 代码审查、文档生成、多源数据分析

### 局限

- 编排器是信息瓶颈：子 Agent 之间的信息必须经过编排器中转
- 每次中转都可能丢失或压缩关键细节

---

## 模式三：Shared State（共享状态）

### 原理

没有中央协调者。多个 Agent 通过读写一个共享存储来协作。每个 Agent 自主运行，读取他人的发现，写入自己的结果。

```
  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │ 研究员    │  │ 批评者    │  │ 综合者    │
  │Researcher │  │ Critic   │  │Synthesizer│
  └────┬─────┘  └────┬─────┘  └────┬─────┘
       │  读/写       │  读/写       │  读/写
       ▼              ▼              ▼
  ┌──────────────────────────────────────────┐
  │          SharedStateStore                 │
  │                                          │
  │  topic:     "蛋白质折叠..."    (v1, user) │
  │  finding_1: "AlphaFold 用..."  (v1, 研究) │
  │  critique_1: "证据不足..."     (v1, 批评) │
  │  synthesis:  "综合来看..."     (v2, 综合) │
  │                                          │
  │  冲突策略: version_check / last_write_wins │
  └──────────────────────────────────────────┘

       终止条件（任一触发即停止）：
       - TimeBudget(120秒)
       - MaxIterations(5轮)
       - ConvergenceThreshold(无新内容)
       - EvaluatorTermination(评估 Agent 判断)
```

### 核心机制

**共享存储** — `SharedStateStore` 是一个带版本号的键值存储：

```python
store = SharedStateStore(conflict_strategy="version_check")

# 写入（自动递增版本号）
await store.write("finding_1", "AlphaFold 使用了...", author="researcher")

# 读取
entry = await store.read("finding_1")
# entry.value, entry.author, entry.version, entry.timestamp
```

两种冲突策略：
- `version_check` — 写入时检查版本号，不匹配则抛 `ConflictError`（乐观并发控制）
- `last_write_wins` — 后写覆盖前写，不检查冲突

**终止条件** — 博文特别强调：没有显式终止条件的共享状态系统会无限循环烧 token。框架提供四种可组合的终止条件：

```python
termination_conditions=[
    TimeBudget(max_seconds=120),              # 时间预算
    MaxIterations(max_iterations=5),           # 最大迭代轮数
    ConvergenceThreshold(stable_iterations=2), # 连续 N 轮无新内容
    EvaluatorTermination(evaluator=eval_agent),# 评估 Agent 决定停止
]
# 任一条件触发即停止
```

### 完整示例：研究综合

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, SharedStatePattern, SharedStateStore,
    TimeBudget, MaxIterations,
)

store = SharedStateStore(conflict_strategy="last_write_wins")

researcher = Agent(AgentConfig(
    name="researcher",
    system_prompt="你负责调研，把发现写入共享状态。",
))
critic = Agent(AgentConfig(
    name="critic",
    system_prompt="你负责批判性评估，指出证据不足之处。",
))
synthesizer = Agent(AgentConfig(
    name="synthesizer",
    system_prompt="你负责综合所有发现和批评，生成综述。",
))

pattern = SharedStatePattern(
    agents=[researcher, critic, synthesizer],
    store=store,
    termination_conditions=[
        TimeBudget(max_seconds=120),
        MaxIterations(max_iterations=3),
    ],
    agent_instructions={
        "researcher": "调研主题相关的关键事实。",
        "critic": "评估当前发现的质量和完整性。",
        "synthesizer": "综合所有发现和批评。",
    },
)

async def main():
    await store.write("topic", "Transformer 对蛋白质折叠的影响", author="user")
    result = await pattern.run()
    print(f"迭代: {result.iterations}, 终止原因: {result.termination_reason}")

asyncio.run(main())
```

### 适用场景

- 协作研究（多角度调研同一问题）
- Agent 的发现需要实时共享给其他 Agent
- 需要去中心化、无单点故障的架构

### 局限

- 没有显式协调，Agent 可能重复工作
- 反应式循环：A 写入 → B 读到后写入 → A 又读到... 不收敛地烧 token
- 行为涌现而非设计，结果不如编排模式可预测

---

## 模式选择指南

博文给出的决策逻辑：

| 你的情况 | 选择 |
|---------|------|
| 输出质量关键，有明确评估标准 | Generator-Verifier |
| 任务分解清晰，子任务有界 | Orchestrator-Subagent |
| 协作研究，Agent 需要共享发现 | Shared State |
| 需要去中心化、无单点故障 | Shared State |
| 不确定选哪个 | 从 Orchestrator-Subagent 开始 |

**演进路径**：

- 当编排器中的条件分支越来越多 → 考虑 Message Bus（本框架未实现）
- 当子 Agent 之间需要互相通信而不只是汇报结果 → 考虑 Shared State
- 当子任务需要跨多轮保持状态 → 考虑 Agent Teams（本框架未实现）

---

## 模式组合

博文指出，生产系统经常组合多种模式。比如，编排器的某个子 Agent 内部可以使用 Generator-Verifier：

```python
# 子 Agent 内部嵌套 Generator-Verifier
code_pipeline = GeneratorVerifier(code_gen, code_ver, criteria=[...])

# 把它作为编排器的一个子 Agent
class CodeGenSubagent:
    async def run(self, messages):
        task = messages[0]["content"]
        result = await code_pipeline.run(task)
        return AgentResult(output=result.output, turns=[])
```

这是手动组合，不是框架魔法。组合点因场景而异，刻意抽象反而限制灵活性。

---

## 可观测性

所有模式都支持 `hooks` 参数。通过 `LoggingHooks` 可以追踪每一轮 API 调用、工具执行和模式事件：

```python
import logging
from claude_multi_agent import LoggingHooks

logging.basicConfig(level=logging.INFO)
hooks = LoggingHooks()

# 传给任何模式
pipeline = GeneratorVerifier(..., hooks=hooks)
```

自定义 hooks 只需继承 `AgentHooks`，覆盖你关心的方法：

```python
from claude_multi_agent import AgentHooks, PatternEvent

class MyHooks(AgentHooks):
    async def on_pattern_event(self, event: PatternEvent):
        if event.event_type == "verification_complete":
            print(f"验证结果: {event.data}")
```

---

## 延伸阅读

- [Building effective agents](https://www.anthropic.com/research/building-effective-agents) — 单 Agent 模式
- [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering) — 上下文管理
- [Common workflow patterns for AI agents](https://www.anthropic.com/research/common-workflow-patterns) — 工作流模式
