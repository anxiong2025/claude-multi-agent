# claude-multi-agent

基于 Anthropic Claude API 的多 Agent 协调框架。

实现了 Anthropic 官方博文推荐的三种核心协调模式：

```
┌────────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ Generator-Verifier │ │   Orchestrator   │ │   Shared State   │
│ 生成-验证循环       │ │  编排-子Agent派发  │ │  共享状态协作      │
└────────┬───────────┘ └────────┬─────────┘ └────────┬─────────┘
         │                      │                     │
         │          组合（不是继承）                     │
         └──────────────────────┼─────────────────────┘
                                ▼
                     ┌────────────────────┐
                     │   Agent (基础单元)   │
                     │  config + tools +   │
                     │  AsyncAnthropic     │
                     └────────┬───────────┘
                              ▼
                     ┌────────────────────┐
                     │  Anthropic Claude   │
                     │       API          │
                     └────────────────────┘
```

> 参考：[Building multi-agent systems](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them) / [Multi-agent coordination patterns](https://claude.com/blog/multi-agent-coordination-patterns)

## 安装

```bash
# 使用 uv
uv add claude-multi-agent

# 或 pip
pip install claude-multi-agent
```

## 三种模式速览

### 1. Generator-Verifier（生成-验证）

一个 Agent 生成，另一个 Agent 按明确标准验证。不通过就带反馈重来。

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, GeneratorVerifier, VerificationCriterion,
)

generator = Agent(AgentConfig(name="gen", system_prompt="你是 Python 专家。"))
verifier = Agent(AgentConfig(name="ver", system_prompt="你验证代码正确性。"))

pipeline = GeneratorVerifier(
    generator, verifier,
    criteria=[
        VerificationCriterion(name="correctness", description="代码正确运行"),
        VerificationCriterion(name="edge_cases", description="处理边界情况"),
    ],
    max_iterations=3,
)

result = asyncio.run(pipeline.run("写一个斐波那契函数"))
print(f"通过: {result.accepted}, 迭代: {result.iterations}")
```

### 2. Orchestrator-Subagent（编排-子 Agent）

编排器分解任务，派发给专业子 Agent 并行执行，最后综合结果。

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, Orchestrator, SubagentSpec,
)

orchestrator = Agent(AgentConfig(name="lead", system_prompt="你是审查负责人。"))

review = Orchestrator(
    orchestrator,
    subagents=[
        SubagentSpec(
            name="security",
            agent=Agent(AgentConfig(name="sec", system_prompt="你是安全专家。")),
            description="审查安全漏洞",
        ),
        SubagentSpec(
            name="performance",
            agent=Agent(AgentConfig(name="perf", system_prompt="你是性能工程师。")),
            description="审查性能问题",
        ),
    ],
    max_parallel=2,
)

result = asyncio.run(review.run("审查这段代码：..."))
```

### 3. Shared State（共享状态）

多个 Agent 通过共享存储自主协作，无中央协调者。

```python
import asyncio
from claude_multi_agent import (
    Agent, AgentConfig, SharedStatePattern, SharedStateStore,
    TimeBudget, MaxIterations,
)

store = SharedStateStore(conflict_strategy="last_write_wins")

pattern = SharedStatePattern(
    agents=[
        Agent(AgentConfig(name="researcher", system_prompt="你负责调研。")),
        Agent(AgentConfig(name="critic", system_prompt="你负责批判性评估。")),
        Agent(AgentConfig(name="synthesizer", system_prompt="你负责综合。")),
    ],
    store=store,
    termination_conditions=[
        TimeBudget(max_seconds=120),
        MaxIterations(max_iterations=3),
    ],
)

async def main():
    await store.write("topic", "Transformer 对蛋白质折叠的影响", author="user")
    result = await pattern.run()
    print(f"迭代: {result.iterations}, 终止: {result.termination_reason}")

asyncio.run(main())
```

## 项目结构

```
src/claude_multi_agent/
├── agent.py                        # Agent 基础单元（API 调用 + 工具循环）
├── types.py                        # AgentConfig, AgentResult, Turn, Usage
├── tools.py                        # Tool 类 + @tool 装饰器
├── hooks.py                        # 可观测性回调
├── errors.py                       # 自定义异常
└── patterns/
    ├── generator_verifier.py       # 生成-验证模式
    ├── orchestrator.py             # 编排-子Agent 模式
    └── shared_state.py             # 共享状态模式
```

## 开发

```bash
uv sync
uv run pytest tests/ -v
```

## 文档

详细的模式原理、架构图和使用指南见 [docs/guide.md](docs/guide.md)。

## 设计原则

来自 Anthropic 博文的核心建议：

- **先用单 Agent** — 多 Agent 有 3-10 倍的 token 开销，确认需要再用
- **按上下文分解，不按工作类型分解** — 共享上下文的工作放在同一个 Agent
- **显式验证标准** — 避免"早期胜利问题"，验证器必须有具体的评估标准
- **显式终止条件** — 所有循环都必须有明确的退出条件
