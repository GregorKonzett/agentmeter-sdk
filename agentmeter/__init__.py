"""
AgentMeter -- Track LLM costs per user.

Usage:
    import agentmeter

    agentmeter.init(api_key="am_live_xxx")

    with agentmeter.identify(user_id="user_123"):
        response = client.chat.completions.create(...)
"""

from agentmeter.config import _global_config
from agentmeter.transport import BatchTransport
from agentmeter.identify import identify, get_current_identity
from agentmeter.patchers import patch_all, unpatch_all

_transport: BatchTransport | None = None


def init(
    api_key: str,
    endpoint: str = "https://api.edesto.com",
    flush_interval: float = 5.0,
    max_batch_size: int = 100,
    enabled: bool = True,
    debug: bool = False,
) -> None:
    """
    Initialize AgentMeter. Must be called before any LLM client is created.
    Patches supported LLM client libraries automatically.
    """
    global _transport

    if not api_key:
        raise ValueError("api_key is required")

    if _transport is not None:
        _transport.shutdown()

    _global_config.update(
        api_key=api_key,
        endpoint=endpoint,
        flush_interval=flush_interval,
        max_batch_size=max_batch_size,
        enabled=enabled,
        debug=debug,
    )

    if not enabled:
        return

    _transport = BatchTransport(
        api_key=api_key,
        endpoint=endpoint,
        flush_interval=flush_interval,
        max_batch_size=max_batch_size,
        debug=debug,
    )

    patch_all(_transport)


def flush() -> None:
    """Force flush pending events. Call before process exit."""
    if _transport:
        _transport.flush()


def shutdown() -> None:
    """Flush and stop background transport thread."""
    global _transport
    if _transport:
        _transport.shutdown()
        _transport = None
    unpatch_all()
