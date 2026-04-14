"""Shared State example: collaborative research synthesis.

Multiple agents (researcher, critic, synthesizer) collaborate through
a shared state store to investigate a topic from different angles.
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

store = SharedStateStore(conflict_strategy="last_write_wins")

researcher = Agent(
    AgentConfig(
        name="researcher",
        system_prompt=(
            "You are a thorough researcher. Read what others have written "
            "in the shared state, identify knowledge gaps, and add new findings. "
            "Write your findings under descriptive keys like 'finding_<topic>'."
        ),
    )
)

critic = Agent(
    AgentConfig(
        name="critic",
        system_prompt=(
            "You critically evaluate research findings. Read all entries in "
            "the shared state, identify weak claims or missing evidence, and "
            "write critiques under keys like 'critique_<topic>'."
        ),
    )
)

synthesizer = Agent(
    AgentConfig(
        name="synthesizer",
        system_prompt=(
            "You synthesize research and critiques into coherent summaries. "
            "Read all state entries and produce an updated synthesis under "
            "the key 'synthesis'. Build on previous synthesis if it exists."
        ),
    )
)

pattern = SharedStatePattern(
    agents=[researcher, critic, synthesizer],
    store=store,
    termination_conditions=[
        TimeBudget(max_seconds=180),
        MaxIterations(max_iterations=3),
    ],
    agent_instructions={
        "researcher": "Find and document key facts about the research topic.",
        "critic": "Evaluate the quality and completeness of current findings.",
        "synthesizer": "Create a coherent synthesis of all findings and critiques.",
    },
    hooks=LoggingHooks(),
)


async def main() -> None:
    # Seed the topic
    await store.write(
        "topic",
        "The impact of transformer architectures on protein folding prediction",
        author="user",
    )

    result = await pattern.run()

    print(f"\nCompleted in {result.iterations} iterations ({result.elapsed:.1f}s)")
    print(f"Terminated by: {result.termination_reason}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Final state keys: {list(result.final_state.keys())}")

    synthesis = result.final_state.get("synthesis")
    if synthesis:
        print(f"\n--- Synthesis ---\n{synthesis.value}")


if __name__ == "__main__":
    asyncio.run(main())
