"""
模式一：Generator-Verifier（生成-验证）
======================================

核心思想：一个 Agent 生成，另一个 Agent 验证。
验证不通过就带着反馈重新生成，直到通过或达到最大迭代次数。

关键点：
- 验证器必须有【具体标准】，否则会橡皮图章式放行（早期胜利问题）
- 支持 pass_fail（通过/不通过）和 score（评分制）两种检查类型
- 三种兜底策略：best_effort（最佳尝试）、last（最后一次）、raise（抛异常）

运行方式：
    export ANTHROPIC_API_KEY="your-key"
    python tutorials/01_generator_verifier.py
"""

import asyncio
import subprocess

from claude_multi_agent import (
    Agent,
    AgentConfig,
    GeneratorVerifier,
    LoggingHooks,
    Tool,
    VerificationCriterion,
)

# ============================================================
# 第一步：定义工具
# 验证器需要一个能运行代码的工具来实际验证生成的代码
# ============================================================

def run_python(code: str) -> str:
    """在子进程中执行 Python 代码，返回输出和错误信息。"""
    result = subprocess.run(
        ["python3", "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return (
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}\n"
        f"return_code: {result.returncode}"
    )


run_python_tool = Tool(
    run_python,
    name="run_python",
    description="Execute Python code and return stdout/stderr/return_code.",
)

# ============================================================
# 第二步：创建两个 Agent
# 生成器：只写代码，不解释
# 验证器：写测试并运行，严格检查
# ============================================================

generator = Agent(
    AgentConfig(
        name="code_generator",
        system_prompt=(
            "你是 Python 专家。根据需求生成干净、正确的代码。"
            "只输出代码，不要解释。"
        ),
    )
)

verifier = Agent(
    AgentConfig(
        name="test_verifier",
        system_prompt=(
            "你通过编写和运行测试来验证代码。必须严格测试，"
            "包括边界情况。必须使用 run_python 工具实际执行测试。"
        ),
    ),
    tools=[run_python_tool],
)

# ============================================================
# 第三步：定义验证标准
# 这是对抗"早期胜利问题"的关键——标准必须具体、可评估
# ============================================================

criteria = [
    # pass_fail 类型：要么通过，要么不通过
    VerificationCriterion(
        name="correctness",
        description="代码对所有测试用例产生正确输出",
    ),
    VerificationCriterion(
        name="no_errors",
        description="代码运行无异常、无语法错误",
    ),
    # score 类型：0-1 评分，超过 threshold 才算通过
    VerificationCriterion(
        name="edge_cases",
        description="代码处理边界情况（空输入、零、负数）",
        check_type="score",
        threshold=0.7,
    ),
]

# ============================================================
# 第四步：组装 Pipeline 并运行
# ============================================================

pipeline = GeneratorVerifier(
    generator,
    verifier,
    criteria,
    max_iterations=3,          # 最多重试 3 次
    fallback="best_effort",    # 耗尽次数后返回最佳结果
    hooks=LoggingHooks(),      # 可观测性
)


async def main() -> None:
    result = await pipeline.run(
        "写一个 Python 函数 `sieve(n)`，用埃拉托色尼筛法返回 n 以内的所有素数。"
    )

    print(f"\n{'='*50}")
    print(f"验证通过: {result.accepted}")
    print(f"迭代次数: {result.iterations}")
    print(f"总 token: {result.total_tokens}")
    print(f"\n--- 生成的代码 ---\n{result.output}")

    # 查看每次迭代的详情
    for record in result.history:
        v = record.verification
        status = "PASS" if v and v.passed else "FAIL"
        print(f"\n迭代 {record.iteration}: {status}")
        if v:
            for name, cr in v.criteria_results.items():
                print(f"  {name}: {'pass' if cr.passed else 'fail'} (score={cr.score})")


if __name__ == "__main__":
    asyncio.run(main())
