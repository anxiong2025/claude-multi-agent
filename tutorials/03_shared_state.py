"""
模式三：Shared State（共享状态）
================================

核心思想：没有中央协调者。多个 Agent 通过读写一个共享存储来协作。
每个 Agent 自主运行，读取他人发现，写入自己结果。

核心机制：
    - SharedStateStore：带版本号的键值存储
    - 冲突策略：version_check（乐观并发控制）或 last_write_wins
    - Agent 自动获得 read_state / write_state / list_state_keys 三个工具

关键警告：
    没有显式终止条件的共享状态系统会无限循环烧 token！
    必须设置至少一个终止条件：
    - TimeBudget(秒) — 时间预算
    - MaxIterations(轮) — 最大迭代轮数
    - ConvergenceThreshold(稳定轮数) — 连续 N 轮无新内容
    - EvaluatorTermination(agent) — 评估 Agent 决定停止

运行方式：
    export ANTHROPIC_API_KEY="your-key"
    python tutorials/03_shared_state.py
"""

import asyncio

from claude_multi_agent import (
    Agent,
    AgentConfig,
    LoggingHooks,
    MaxIterations,
    SharedStatePattern,
    SharedStateStore,
    TimeBudget,
)

# ============================================================
# 第一步：创建共享存储
# last_write_wins 适合协作场景，不需要处理冲突
# version_check 适合需要严格一致性的场景
# ============================================================

store = SharedStateStore(conflict_strategy="last_write_wins")

# ============================================================
# 第二步：创建多个自主 Agent
# 每个 Agent 有自己的角色，通过共享存储协作
# ============================================================

researcher = Agent(
    AgentConfig(
        name="researcher",
        system_prompt=(
            "你是细致的研究员。先用 list_state_keys 查看已有内容，"
            "用 read_state 读取他人发现，识别知识空白，"
            "然后用 write_state 写入你的新发现。"
            "使用描述性 key，如 finding_alphafold、finding_esmfold。"
        ),
    )
)

critic = Agent(
    AgentConfig(
        name="critic",
        system_prompt=(
            "你是批判性评估者。读取所有共享状态中的条目，"
            "找出论证薄弱、证据不足的地方，写入你的评论。"
            "使用 key 如 critique_evidence、critique_methodology。"
        ),
    )
)

synthesizer = Agent(
    AgentConfig(
        name="synthesizer",
        system_prompt=(
            "你负责综合所有发现和批评，生成结构化的综述。"
            "读取所有条目，写入 key='synthesis'。"
            "如果已有 synthesis，在此基础上改进。"
        ),
    )
)

# ============================================================
# 第三步：组装模式（必须设置终止条件！）
# ============================================================

pattern = SharedStatePattern(
    agents=[researcher, critic, synthesizer],
    store=store,
    termination_conditions=[
        TimeBudget(max_seconds=180),     # 最多 3 分钟
        MaxIterations(max_iterations=3), # 最多 3 轮
    ],
    # 每轮给每个 Agent 的额外指令
    agent_instructions={
        "researcher": "调研主题相关的关键事实和最新进展。",
        "critic": "评估当前发现的质量、完整性和证据强度。",
        "synthesizer": "综合所有发现和批评，生成连贯的综述。",
    },
    hooks=LoggingHooks(),
)


async def main() -> None:
    # 种入研究主题
    await store.write(
        "topic",
        "Transformer 架构对蛋白质折叠预测的影响",
        author="user",
    )

    result = await pattern.run()

    print(f"\n{'='*50}")
    print(f"完成迭代: {result.iterations} 轮")
    print(f"耗时: {result.elapsed:.1f} 秒")
    print(f"终止原因: {result.termination_reason}")
    print(f"总 token: {result.total_tokens}")
    print(f"最终状态 keys: {list(result.final_state.keys())}")

    # 打印最终综述
    synthesis = result.final_state.get("synthesis")
    if synthesis:
        print(f"\n--- 综述 ---\n{synthesis.value}")

    # 查看所有状态条目
    print(f"\n--- 全部状态 ---")
    for key, entry in result.final_state.items():
        print(f"  {key} (v{entry.version}, by {entry.author}): {str(entry.value)[:80]}...")


if __name__ == "__main__":
    asyncio.run(main())
