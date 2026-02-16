class AgentMeterError(Exception):
    """Base exception for AgentMeter SDK."""


class ConfigurationError(AgentMeterError):
    """Raised when SDK is misconfigured."""


class TransportError(AgentMeterError):
    """Raised when event transport fails (internal use, never exposed to caller)."""
