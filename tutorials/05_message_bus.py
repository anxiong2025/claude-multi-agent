"""
模式五：Message Bus（消息总线）
===============================

核心思想：Agent 通过发布/订阅（pub/sub）通信。
路由器把事件投递给订阅了该主题的 Agent，
Agent 处理后可以发布新事件，形成事件驱动的流水线。

和 Orchestrator 的核心区别：
    - Orchestrator：工作流预先确定，编排器按固定流程派发
    - Message Bus：工作流从事件中涌现，按事件类型动态路由

适用场景：
    - 安全告警流水线（告警 → 分类 → 调查 → 响应）
    - 内容审核管道（内容 → 分类 → 审核 → 处理）
    - Agent 生态不断增长的系统

不适用：
    - 工作流固定且简单（用 Orchestrator 就够了）
    - 需要严格追踪因果链（事件级联难以调试）

运行方式：
    export ANTHROPIC_API_KEY="your-key"
    python tutorials/05_message_bus.py
"""

import asyncio

from claude_multi_agent import (
    Agent,
    AgentConfig,
    BusAgentSpec,
    Event,
    LoggingHooks,
    MessageBus,
)

# ============================================================
# 第一步：定义消息总线上的 Agent
# 每个 Agent 订阅（subscribes）自己关心的主题，
# 可以发布（publishes）到其他主题
# ============================================================

agents = [
    # 分类 Agent：接收原始告警，分类后发布到对应主题
    BusAgentSpec(
        name="triage",
        agent=Agent(
            AgentConfig(
                name="triage",
                system_prompt=(
                    "你是安全告警分类专家。收到告警后分析严重程度和类型。"
                    "如果是网络相关告警，发布到 'network_alert' 主题。"
                    "如果是认证相关告警，发布到 'auth_alert' 主题。"
                    "使用 publish_event 工具发布分类结果。"
                ),
            )
        ),
        subscribes=("raw_alert",),
        publishes=("network_alert", "auth_alert"),
    ),
    # 网络调查 Agent：处理网络告警
    BusAgentSpec(
        name="network_investigator",
        agent=Agent(
            AgentConfig(
                name="network_investigator",
                system_prompt=(
                    "你是网络安全调查专家。分析网络告警，"
                    "调查 IP、端口、流量模式。"
                    "调查完毕后用 publish_event 发布到 'response' 主题。"
                ),
            )
        ),
        subscribes=("network_alert",),
        publishes=("response",),
    ),
    # 认证调查 Agent：处理认证告警
    BusAgentSpec(
        name="auth_investigator",
        agent=Agent(
            AgentConfig(
                name="auth_investigator",
                system_prompt=(
                    "你是身份认证安全专家。分析认证相关告警，"
                    "调查登录异常、凭据泄露、权限提升。"
                    "调查完毕后用 publish_event 发布到 'response' 主题。"
                ),
            )
        ),
        subscribes=("auth_alert",),
        publishes=("response",),
    ),
    # 响应协调 Agent：收集调查结果，制定响应措施
    BusAgentSpec(
        name="response_coordinator",
        agent=Agent(
            AgentConfig(
                name="response_coordinator",
                system_prompt=(
                    "你是安全响应协调员。收到调查结果后，"
                    "制定具体的响应措施和修复建议。"
                ),
            )
        ),
        subscribes=("response",),
        publishes=(),  # 终端节点，不再发布
    ),
]

# ============================================================
# 第二步：组装消息总线并运行
# max_rounds 限制事件传播轮数，防止无限级联
# ============================================================

bus = MessageBus(
    agents,
    max_rounds=5,
    hooks=LoggingHooks(),
)


async def main() -> None:
    # 发送一个原始安全告警到总线
    initial_events = [
        Event(
            topic="raw_alert",
            payload=(
                "检测到异常：IP 192.168.1.105 在 5 分钟内尝试了 "
                "847 次 SSH 登录，均使用不同的用户名。"
                "同时该 IP 对内网 10.0.0.0/24 进行了端口扫描。"
            ),
            source="monitoring_system",
        )
    ]

    result = await bus.run(initial_events)

    print(f"\n{'='*50}")
    print(f"事件总数: {len(result.all_events)}")
    print(f"传播轮数: {result.rounds}")
    print(f"总 token: {result.total_tokens}")

    print(f"\n--- 事件流 ---")
    for event in result.all_events:
        print(f"  [{event.topic}] from {event.source}: {event.payload[:80]}...")


if __name__ == "__main__":
    asyncio.run(main())
