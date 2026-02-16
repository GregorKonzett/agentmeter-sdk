"""Tests for agentmeter.types -- Event dataclass."""

from agentmeter.types import Event


class TestEvent:
    def test_create_event_with_required_fields(self):
        event = Event(
            provider="openai",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=50,
        )
        assert event.provider == "openai"
        assert event.model == "gpt-4o"
        assert event.input_tokens == 100
        assert event.output_tokens == 50

    def test_default_fields(self):
        event = Event(
            provider="anthropic",
            model="claude-sonnet-4-5-20250929",
            input_tokens=200,
            output_tokens=80,
        )
        assert event.user_id_tag is None
        assert event.session_id_tag is None
        assert event.metadata == {}
        assert event.latency_ms == 0
        assert event.sdk_version == "0.1.0"
        assert event.timestamp  # should be a non-empty ISO string

    def test_create_event_with_all_fields(self):
        event = Event(
            provider="openai",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=50,
            user_id_tag="user_123",
            session_id_tag="sess_abc",
            metadata={"agent": "support-bot"},
            latency_ms=820,
        )
        assert event.user_id_tag == "user_123"
        assert event.session_id_tag == "sess_abc"
        assert event.metadata == {"agent": "support-bot"}
        assert event.latency_ms == 820

    def test_to_dict_returns_all_fields(self):
        event = Event(
            provider="openai",
            model="gpt-4o",
            input_tokens=1500,
            output_tokens=300,
            user_id_tag="user_123",
            session_id_tag="sess_abc",
            metadata={"agent": "support-bot"},
            latency_ms=820,
        )
        d = event.to_dict()
        assert d["provider"] == "openai"
        assert d["model"] == "gpt-4o"
        assert d["input_tokens"] == 1500
        assert d["output_tokens"] == 300
        assert d["user_id_tag"] == "user_123"
        assert d["session_id_tag"] == "sess_abc"
        assert d["metadata"] == {"agent": "support-bot"}
        assert d["latency_ms"] == 820
        assert d["sdk_version"] == "0.1.0"
        assert "timestamp" in d

    def test_to_dict_with_defaults(self):
        event = Event(provider="anthropic", model="claude-sonnet-4-5-20250929", input_tokens=10, output_tokens=5)
        d = event.to_dict()
        assert d["user_id_tag"] is None
        assert d["session_id_tag"] is None
        assert d["metadata"] == {}
        assert d["latency_ms"] == 0

    def test_timestamp_is_iso_format(self):
        from datetime import datetime
        event = Event(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
        # Should be parseable as ISO 8601
        parsed = datetime.fromisoformat(event.timestamp)
        assert parsed is not None
