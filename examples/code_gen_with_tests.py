"""Generator-Verifier example: code generation with test verification.

The generator writes Python code, the verifier runs tests to check correctness.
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


def run_python(code: str) -> str:
    """Execute Python code in a subprocess and return stdout/stderr."""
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

generator = Agent(
    AgentConfig(
        name="code_generator",
        system_prompt=(
            "You are an expert Python developer. "
            "Generate clean, correct Python code. "
            "Output ONLY the code, no explanation."
        ),
    )
)

verifier = Agent(
    AgentConfig(
        name="test_verifier",
        system_prompt=(
            "You verify Python code by writing and running tests. "
            "Be strict: run multiple test cases including edge cases. "
            "You MUST use the run_python tool to actually execute tests."
        ),
    ),
    tools=[run_python_tool],
)

criteria = [
    VerificationCriterion(
        name="correctness",
        description="Code produces expected output for all test cases",
    ),
    VerificationCriterion(
        name="no_errors",
        description="Code runs without exceptions or syntax errors",
    ),
    VerificationCriterion(
        name="edge_cases",
        description="Code handles edge cases (empty input, zero, negative numbers)",
        check_type="score",
        threshold=0.7,
    ),
]

pipeline = GeneratorVerifier(
    generator,
    verifier,
    criteria,
    max_iterations=3,
    fallback="best_effort",
    hooks=LoggingHooks(),
)


async def main() -> None:
    result = await pipeline.run(
        "Write a Python function `sieve(n)` that returns all prime numbers "
        "up to n using the Sieve of Eratosthenes algorithm."
    )
    print(f"\nAccepted: {result.accepted}")
    print(f"Iterations: {result.iterations}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"\n--- Generated Code ---\n{result.output}")


if __name__ == "__main__":
    asyncio.run(main())
