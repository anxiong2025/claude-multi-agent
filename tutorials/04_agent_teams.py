"""
模式四：Agent Teams（Agent 团队）
=================================

核心思想：协调者把任务分配给持久化的 worker（队友），
队友从共享队列认领任务，跨多个任务保持上下文。

和 Orchestrator 的核心区别：
    - Orchestrator 的子 Agent：做完一个任务就销毁，每次从零开始
    - Agent Teams 的队友：跨多个任务保持活跃，上下文持续积累

适用场景：
    - 大规模代码库迁移（每个队友负责一个服务）
    - 批量文档处理（队友积累领域知识越做越快）
    - 需要持续多步工作的独立子任务

不适用：
    - 子任务之间有强依赖（队友之间无法直接通信）
    - 子任务共享资源（可能产生冲突）

运行方式：
    export ANTHROPIC_API_KEY="your-key"
    python tutorials/04_agent_teams.py
"""

import asyncio

from claude_multi_agent import (
    Agent,
    AgentConfig,
    AgentTeam,
    LoggingHooks,
    TeammateSpec,
)

# ============================================================
# 第一步：创建协调者 Agent
# 负责最终综合所有队友的工作成果
# ============================================================

coordinator = Agent(
    AgentConfig(
        name="migration_lead",
        system_prompt=(
            "你是技术迁移负责人。负责综合团队的迁移报告，"
            "生成统一的迁移总结和注意事项。"
        ),
    )
)

# ============================================================
# 第二步：创建队友（持久化 worker）
# 每个队友跨多个任务保持上下文，越做越了解项目
# ============================================================

teammates = [
    TeammateSpec(
        name="backend_specialist",
        agent=Agent(
            AgentConfig(
                name="backend_specialist",
                system_prompt=(
                    "你是后端迁移专家。分析每个模块的依赖、API 变更、"
                    "数据库影响。你会处理多个相关模块，利用之前模块的"
                    "经验来改进后续模块的迁移方案。"
                ),
            )
        ),
        description="负责后端模块迁移",
    ),
    TeammateSpec(
        name="frontend_specialist",
        agent=Agent(
            AgentConfig(
                name="frontend_specialist",
                system_prompt=(
                    "你是前端迁移专家。分析组件变更、路由调整、"
                    "状态管理迁移。你会处理多个相关页面，利用之前"
                    "页面的经验来改进后续迁移。"
                ),
            )
        ),
        description="负责前端页面迁移",
    ),
]

# ============================================================
# 第三步：组装团队并运行
# 队友从共享队列认领任务，上下文跨任务累积
# ============================================================

team = AgentTeam(
    coordinator,
    teammates,
    hooks=LoggingHooks(),
)


async def main() -> None:
    # 多个独立的迁移任务
    tasks = [
        "将用户认证模块从 Express.js 迁移到 FastAPI，分析依赖变更和 API 接口差异。",
        "将订单处理模块从 Express.js 迁移到 FastAPI，注意数据库 ORM 从 Sequelize 到 SQLAlchemy 的变化。",
        "将前端登录页面从 React Class 组件迁移到 React Hooks，保持现有功能不变。",
        "将前端商品列表页从 React Class 组件迁移到 React Hooks，注意分页和筛选状态管理。",
    ]

    result = await team.run(tasks)

    print(f"\n{'='*50}")
    print(f"总 token: {result.total_tokens}")
    print(f"完成任务: {len(result.task_results)} 个")

    for task_id, output in result.task_results.items():
        print(f"\n--- {task_id} ---")
        print(output[:200] + "...")

    print(f"\n{'='*50}")
    print("--- 综合迁移报告 ---")
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
