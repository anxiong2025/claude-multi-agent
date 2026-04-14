"""Generator-Verifier pattern: iterative generation with structured verification."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Literal, Sequence

from anthropic.types import MessageParam

from claude_multi_agent.agent import Agent
from claude_multi_agent.errors import MaxIterationsExceeded
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.types import AgentResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerificationCriterion:
    """An explicit, evaluable criterion for verification."""

    name: str
    description: str
    check_type: Literal["pass_fail", "score"] = "pass_fail"
    threshold: float = 1.0


@dataclass
class CriterionResult:
    """Result of evaluating a single criterion."""

    criterion: str
    passed: bool
    score: float
    reasoning: str


@dataclass
class VerificationResult:
    """Structured result from the verifier."""

    passed: bool
    criteria_results: dict[str, CriterionResult]
    feedback: str
    confidence: float


@dataclass
class IterationRecord:
    """Record of one generate-verify cycle."""

    iteration: int
    generated_output: str
    verification: VerificationResult | None
    generator_tokens: int
    verifier_tokens: int


@dataclass
class GeneratorVerifierResult:
    """Final result of the generate-verify loop."""

    output: str
    accepted: bool
    iterations: int
    history: list[IterationRecord]
    total_tokens: int = 0


class GeneratorVerifier:
    """Generator-Verifier pattern.

    A generator produces output, a verifier evaluates it against explicit
    criteria, and rejected outputs loop back with feedback.
    """

    def __init__(
        self,
        generator: Agent,
        verifier: Agent,
        criteria: Sequence[VerificationCriterion],
        *,
        max_iterations: int = 3,
        fallback: Literal["best_effort", "last", "raise"] = "best_effort",
        hooks: AgentHooks | None = None,
    ) -> None:
        self.generator = generator
        self.verifier = verifier
        self.criteria = list(criteria)
        self.max_iterations = max_iterations
        self.fallback = fallback
        self.hooks = hooks or LoggingHooks()

    async def run(self, task: str) -> GeneratorVerifierResult:
        """Execute the generate-verify loop."""
        history: list[IterationRecord] = []
        gen_messages: list[MessageParam] = [{"role": "user", "content": task}]
        best: tuple[float, str] | None = None
        total_tokens = 0

        for i in range(self.max_iterations):
            await self.hooks.on_pattern_event(
                PatternEvent(
                    pattern="generator_verifier",
                    event_type="iteration_start",
                    agent_name=self.generator.config.name,
                    data={"iteration": i + 1},
                )
            )

            # Generate
            gen_result = await self.generator.run(gen_messages)
            generated = gen_result.output
            total_tokens += gen_result.total_tokens

            # Verify
            ver_prompt = self._build_verification_prompt(task, generated)
            ver_result = await self.verifier.run(
                [{"role": "user", "content": ver_prompt}], max_turns=5
            )
            total_tokens += ver_result.total_tokens
            verification = self._parse_verification(ver_result.output)

            record = IterationRecord(
                iteration=i + 1,
                generated_output=generated,
                verification=verification,
                generator_tokens=gen_result.total_tokens,
                verifier_tokens=ver_result.total_tokens,
            )
            history.append(record)

            avg_score = self._avg_score(verification)
            if best is None or avg_score > best[0]:
                best = (avg_score, generated)

            await self.hooks.on_pattern_event(
                PatternEvent(
                    pattern="generator_verifier",
                    event_type="verification_complete",
                    agent_name=self.verifier.config.name,
                    data={
                        "iteration": i + 1,
                        "passed": verification.passed,
                        "score": avg_score,
                    },
                )
            )

            if verification.passed:
                return GeneratorVerifierResult(
                    output=generated,
                    accepted=True,
                    iterations=i + 1,
                    history=history,
                    total_tokens=total_tokens,
                )

            # Feed back for next iteration
            gen_messages.append({"role": "assistant", "content": generated})
            gen_messages.append(
                {"role": "user", "content": self._build_feedback(verification)}
            )

        return self._apply_fallback(history, best, total_tokens)

    def _build_verification_prompt(self, task: str, output: str) -> str:
        criteria_block = "\n".join(
            f"- **{c.name}**: {c.description} "
            f"(type: {c.check_type}, threshold: {c.threshold})"
            for c in self.criteria
        )
        return (
            "## Verification Task\n\n"
            f"Original request:\n{task}\n\n"
            f"Generated output:\n{output}\n\n"
            f"## Criteria (evaluate EACH one independently)\n{criteria_block}\n\n"
            "Respond with ONLY a JSON object in this exact format:\n"
            '{"passed": <bool>, "criteria_results": {'
            '"<criterion_name>": {"passed": <bool>, "score": <0.0-1.0>, '
            '"reasoning": "<why>"}}, '
            '"feedback": "<actionable feedback>", "confidence": <0.0-1.0>}'
        )

    def _build_feedback(self, verification: VerificationResult) -> str:
        failed = [
            f"- {name}: {r.reasoning}"
            for name, r in verification.criteria_results.items()
            if not r.passed
        ]
        lines = [
            "Your previous output did not pass verification.",
            "",
            "Failed criteria:",
            *failed,
            "",
            f"Verifier feedback: {verification.feedback}",
            "",
            "Please revise your output to address these specific issues.",
        ]
        return "\n".join(lines)

    def _parse_verification(self, raw: str) -> VerificationResult:
        try:
            # Extract JSON from possible markdown code block
            text = raw.strip()
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            data = json.loads(text)
            criteria_results = {}
            for name, cr in data.get("criteria_results", {}).items():
                criteria_results[name] = CriterionResult(
                    criterion=name,
                    passed=cr.get("passed", False),
                    score=cr.get("score", 0.0),
                    reasoning=cr.get("reasoning", ""),
                )
            return VerificationResult(
                passed=data.get("passed", False),
                criteria_results=criteria_results,
                feedback=data.get("feedback", ""),
                confidence=data.get("confidence", 0.0),
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.warning("Failed to parse verification output, treating as failed")
            return VerificationResult(
                passed=False,
                criteria_results={},
                feedback=f"Verifier output could not be parsed: {raw[:200]}",
                confidence=0.0,
            )

    @staticmethod
    def _avg_score(verification: VerificationResult) -> float:
        results = verification.criteria_results.values()
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)

    def _apply_fallback(
        self,
        history: list[IterationRecord],
        best: tuple[float, str] | None,
        total_tokens: int,
    ) -> GeneratorVerifierResult:
        if self.fallback == "raise":
            raise MaxIterationsExceeded(history)
        if self.fallback == "best_effort" and best is not None:
            output = best[1]
        else:
            output = history[-1].generated_output
        return GeneratorVerifierResult(
            output=output,
            accepted=False,
            iterations=len(history),
            history=history,
            total_tokens=total_tokens,
        )
