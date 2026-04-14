"""
模式二：Orchestrator-Subagent（编排-子 Agent）
==============================================

核心思想：一个领导者 Agent 分解任务，多个子 Agent 并行执行，领导者综合结果。

三阶段执行：
    1. 规划 — 编排器分析任务，输出 JSON 格式的任务分配
    2. 并行派发 — asyncio.gather 同时执行所有子 Agent
    3. 综合 — 编排器读取所有结果，生成统一输出

关键设计原则：
    按【上下文边界】分解，不按【工作类型】分解！
    错误：一个写功能、一个写测试、一个审查（每次交接丢上下文）
    正确：一个审安全、一个审性能、一个审可维护性（各自独立）

运行方式：
    export ANTHROPIC_API_KEY="your-key"
    python tutorials/02_orchestrator_subagent.py
"""

import asyncio

from claude_multi_agent import (
    Agent,
    AgentConfig,
    LoggingHooks,
    Orchestrator,
    SubagentSpec,
)

# ============================================================
# 第一步：创建编排器 Agent
# 它负责分析任务、制定计划、最后综合结果
# ============================================================

orchestrator_agent = Agent(
    AgentConfig(
        name="review_lead",
        system_prompt=(
            "你是资深技术负责人，擅长分解审查任务并综合多方反馈。"
            "分析任务后，将其分配给合适的专家。"
        ),
    )
)

# ============================================================
# 第二步：创建子 Agent（每个有自己独立的上下文和专业领域）
# ============================================================

subagents = [
    SubagentSpec(
        name="security_reviewer",
        agent=Agent(
            AgentConfig(
                name="security_reviewer",
                system_prompt=(
                    "你是安全专家。聚焦：SQL 注入、XSS、认证漏洞、"
                    "数据泄露、输入校验。按 Critical/High/Medium/Low 评级。"
                ),
            )
        ),
        description="审查代码安全漏洞",
    ),
    SubagentSpec(
        name="performance_reviewer",
        agent=Agent(
            AgentConfig(
                name="performance_reviewer",
                system_prompt=(
                    "你是性能工程师。聚焦：算法复杂度、内存使用、I/O 模式、"
                    "缓存机会、数据库查询优化。给出具体优化建议。"
                ),
            )
        ),
        description="审查性能问题和优化机会",
    ),
    SubagentSpec(
        name="maintainability_reviewer",
        agent=Agent(
            AgentConfig(
                name="maintainability_reviewer",
                system_prompt=(
                    "你审查代码可维护性。聚焦：命名清晰度、函数拆分、"
                    "SOLID 原则、错误处理模式、测试覆盖。"
                ),
            )
        ),
        description="审查代码可维护性和设计质量",
    ),
]

# ============================================================
# 第三步：组装编排器并运行
# max_parallel 控制并发数，防止 API 限流
# ============================================================

review_system = Orchestrator(
    orchestrator_agent,
    subagents,
    max_parallel=3,
    hooks=LoggingHooks(),
)


async def main() -> None:
    # 一段有多种问题的示例代码
    code = '''\
import sqlite3

def get_user(username):
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    # SQL 注入风险！
    cursor.execute(f"SELECT * FROM users WHERE username = '{username}'")
    result = cursor.fetchone()
    conn.close()
    return result

def process_users():
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    users = cursor.fetchall()
    processed = []
    for user in users:
        # N+1 查询问题！
        data = get_user(user[1])
        processed.append(data)
    conn.close()
    return processed
'''

    result = await review_system.run(
        f"审查这段 Python 代码：\n\n```python\n{code}\n```"
    )

    print(f"\n{'='*50}")
    print(f"总 token: {result.total_tokens}")
    print(f"分配子任务: {len(result.plan)} 个")

    # 查看每个子 Agent 的独立结果
    for sr in result.subtask_results:
        print(f"\n--- {sr.subagent_name} ---")
        print(sr.output[:200] + "...")

    # 最终综合结果
    print(f"\n{'='*50}")
    print("--- 综合审查结果 ---")
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
