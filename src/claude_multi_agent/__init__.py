"""claude-multi-agent: Multi-agent coordination patterns for the Anthropic Claude API."""

from claude_multi_agent._version import __version__

# Core
from claude_multi_agent.agent import Agent
from claude_multi_agent.errors import (
    ClaudeMultiAgentError,
    ConflictError,
    MaxIterationsExceeded,
    SubagentError,
)
from claude_multi_agent.hooks import AgentHooks, LoggingHooks, PatternEvent
from claude_multi_agent.tools import Tool, tool
from claude_multi_agent.types import AgentConfig, AgentResult, ToolCall, Turn, Usage

# Patterns (async-native)
from claude_multi_agent.patterns.generator_verifier import (
    CriterionResult,
    GeneratorVerifier,
    GeneratorVerifierResult,
    VerificationCriterion,
    VerificationResult,
)
from claude_multi_agent.patterns.orchestrator import (
    Orchestrator,
    OrchestratorResult,
    SubagentSpec,
    SubtaskAssignment,
    SubtaskResult,
)
from claude_multi_agent.patterns.agent_teams import (
    AgentTeam,
    TaskItem,
    TaskQueue,
    TeammateSpec,
    TeamResult,
)
from claude_multi_agent.patterns.message_bus import (
    BusAgentSpec,
    Event,
    MessageBus,
    MessageBusResult,
)
from claude_multi_agent.patterns.shared_state import (
    ConvergenceThreshold,
    EvaluatorTermination,
    MaxIterations,
    SharedStatePattern,
    SharedStateResult,
    SharedStateStore,
    StateEntry,
    TimeBudget,
)

__all__ = [
    "__version__",
    # Core
    "Agent",
    "AgentConfig",
    "AgentHooks",
    "AgentResult",
    "ClaudeMultiAgentError",
    "ConflictError",
    "LoggingHooks",
    "MaxIterationsExceeded",
    "PatternEvent",
    "SubagentError",
    "Tool",
    "ToolCall",
    "Turn",
    "Usage",
    "tool",
    # Generator-Verifier
    "CriterionResult",
    "GeneratorVerifier",
    "GeneratorVerifierResult",
    "VerificationCriterion",
    "VerificationResult",
    # Agent Teams
    "AgentTeam",
    "TaskItem",
    "TaskQueue",
    "TeammateSpec",
    "TeamResult",
    # Message Bus
    "BusAgentSpec",
    "Event",
    "MessageBus",
    "MessageBusResult",
    # Orchestrator
    "Orchestrator",
    "OrchestratorResult",
    "SubagentSpec",
    "SubtaskAssignment",
    "SubtaskResult",
    # Shared State
    "ConvergenceThreshold",
    "EvaluatorTermination",
    "MaxIterations",
    "SharedStatePattern",
    "SharedStateResult",
    "SharedStateStore",
    "StateEntry",
    "TimeBudget",
]
