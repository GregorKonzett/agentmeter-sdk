from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Event:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    user_id_tag: str | None = None
    session_id_tag: str | None = None
    metadata: dict = field(default_factory=dict)
    latency_ms: int = 0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    sdk_version: str = "0.1.0"

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "user_id_tag": self.user_id_tag,
            "session_id_tag": self.session_id_tag,
            "metadata": self.metadata,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
            "sdk_version": self.sdk_version,
        }
