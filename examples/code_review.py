"""Orchestrator-Subagent example: multi-faceted code review.

An orchestrator dispatches code to specialized reviewers (security,
performance, maintainability) and synthesizes a unified review.
"""

import asyncio
import sys

from claude_multi_agent import (
    Agent,
    AgentConfig,
    LoggingHooks,
    Orchestrator,
    SubagentSpec,
)

orchestrator_agent = Agent(
    AgentConfig(
        name="review_lead",
        system_prompt=(
            "You are a senior engineering lead conducting code reviews. "
            "Decompose the review into specialized aspects and dispatch "
            "to the appropriate reviewers."
        ),
    )
)

subagents = [
    SubagentSpec(
        name="security_reviewer",
        agent=Agent(
            AgentConfig(
                name="security_reviewer",
                system_prompt=(
                    "You are a security expert. Focus on: injection vulnerabilities, "
                    "auth issues, data exposure, dependency risks, input validation. "
                    "Rate severity as Critical/High/Medium/Low."
                ),
            )
        ),
        description="Reviews code for security vulnerabilities and auth issues",
    ),
    SubagentSpec(
        name="performance_reviewer",
        agent=Agent(
            AgentConfig(
                name="performance_reviewer",
                system_prompt=(
                    "You are a performance engineer. Focus on: algorithmic complexity, "
                    "memory usage, I/O patterns, caching opportunities, database queries. "
                    "Provide concrete optimization suggestions."
                ),
            )
        ),
        description="Reviews code for performance issues and optimization opportunities",
    ),
    SubagentSpec(
        name="maintainability_reviewer",
        agent=Agent(
            AgentConfig(
                name="maintainability_reviewer",
                system_prompt=(
                    "You review code maintainability. Focus on: naming clarity, "
                    "function decomposition, SOLID principles, error handling patterns, "
                    "test coverage gaps."
                ),
            )
        ),
        description="Reviews code for maintainability, readability, and design quality",
    ),
]

review_system = Orchestrator(
    orchestrator_agent,
    subagents,
    max_parallel=3,
    hooks=LoggingHooks(),
)


async def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            code = f.read()
    else:
        code = '''\
import sqlite3

def get_user(username):
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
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
        data = get_user(user[1])
        processed.append(data)
    conn.close()
    return processed
'''

    result = await review_system.run(
        f"Review this Python code:\n\n```python\n{code}\n```"
    )

    print(f"\nTotal tokens: {result.total_tokens}")
    print(f"Subtasks dispatched: {len(result.plan)}")
    print(f"\n--- Unified Review ---\n{result.output}")


if __name__ == "__main__":
    asyncio.run(main())
