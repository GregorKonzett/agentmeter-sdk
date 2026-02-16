"""Tests for agentmeter.patchers.anthropic -- Anthropic monkey-patcher."""

import time
from unittest.mock import MagicMock, AsyncMock

import pytest

from agentmeter.types import Event
from agentmeter.transport import BatchTransport
from agentmeter.identify import identify


# ---------------------------------------------------------------------------
# Helpers: mock Anthropic response objects
# ---------------------------------------------------------------------------

def _mock_usage(input_tokens=200, output_tokens=80):
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    return usage


def _mock_message(model="claude-sonnet-4-5-20250929", input_tokens=200, output_tokens=80):
    msg = MagicMock()
    msg.model = model
    msg.usage = _mock_usage(input_tokens, output_tokens)
    return msg


def _mock_stream_events(model="claude-sonnet-4-5-20250929", input_tokens=200, output_tokens=80):
    """Create mock Anthropic streaming events (message_start, content_block_delta, message_delta)."""
    msg_start = MagicMock()
    msg_start.type = "message_start"
    msg_start.message = MagicMock()
    msg_start.message.model = model
    msg_start.message.usage = MagicMock()
    msg_start.message.usage.input_tokens = input_tokens

    content = MagicMock()
    content.type = "content_block_delta"

    msg_delta = MagicMock()
    msg_delta.type = "message_delta"
    msg_delta.usage = MagicMock()
    msg_delta.usage.output_tokens = output_tokens

    return [msg_start, content, msg_delta]


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _patch_anthropic():
    """Setup: patch anthropic. Teardown: unpatch."""
    from agentmeter.patchers.anthropic import patch_anthropic, unpatch_anthropic

    transport = MagicMock(spec=BatchTransport)
    transport.enqueue = MagicMock()
    patch_anthropic(transport)
    yield transport
    unpatch_anthropic()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPatchingWraps:
    def test_messages_create_is_wrapped(self):
        from anthropic.resources.messages import Messages
        from agentmeter.patchers.anthropic import _originals
        assert Messages.create is not _originals.get("create")

    def test_unpatch_restores_original(self):
        from anthropic.resources.messages import Messages
        from agentmeter.patchers.anthropic import _originals, unpatch_anthropic

        original = _originals["create"]
        unpatch_anthropic()
        assert Messages.create is original


class TestSyncCapture:
    def test_captures_tokens_from_sync_response(self, _patch_anthropic):
        transport = _patch_anthropic
        mock_response = _mock_message(model="claude-sonnet-4-5-20250929", input_tokens=200, output_tokens=80)

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["create"] = MagicMock(return_value=mock_response)
        patch_anthropic(transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)
        result = Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        assert result is mock_response
        event = transport.enqueue.call_args[0][0]
        assert isinstance(event, Event)
        assert event.provider == "anthropic"
        assert event.model == "claude-sonnet-4-5-20250929"
        assert event.input_tokens == 200
        assert event.output_tokens == 80

    def test_preserves_exception(self, _patch_anthropic):
        transport = _patch_anthropic
        import anthropic

        def failing_create(self, *args, **kwargs):
            raise anthropic.RateLimitError(
                message="rate limited",
                response=MagicMock(status_code=429, headers={}),
                body=None,
            )

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["create"] = failing_create
        patch_anthropic(transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)

        with pytest.raises(anthropic.RateLimitError):
            Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        assert not transport.enqueue.called

    def test_uses_identify_context(self, _patch_anthropic):
        transport = _patch_anthropic
        mock_response = _mock_message()

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["create"] = MagicMock(return_value=mock_response)
        patch_anthropic(transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)

        with identify(user_id="u_99", session_id="s_12"):
            Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        event = transport.enqueue.call_args[0][0]
        assert event.user_id_tag == "u_99"
        assert event.session_id_tag == "s_12"

    def test_captures_latency(self, _patch_anthropic):
        transport = _patch_anthropic

        def slow_create(self, *args, **kwargs):
            time.sleep(0.1)
            return _mock_message()

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["create"] = slow_create
        patch_anthropic(transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)
        Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        event = transport.enqueue.call_args[0][0]
        assert event.latency_ms >= 80


class TestAsyncCapture:
    @pytest.mark.asyncio
    async def test_captures_tokens_from_async_response(self, _patch_anthropic):
        transport = _patch_anthropic
        mock_response = _mock_message(model="claude-sonnet-4-5-20250929", input_tokens=300, output_tokens=120)

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["async_create"] = AsyncMock(return_value=mock_response)
        patch_anthropic(transport)

        from anthropic.resources.messages import AsyncMessages
        client = MagicMock(spec=AsyncMessages)
        result = await AsyncMessages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        assert result is mock_response
        event = transport.enqueue.call_args[0][0]
        assert event.input_tokens == 300
        assert event.output_tokens == 120
        assert event.provider == "anthropic"


class TestStreaming:
    def test_streaming_captures_usage(self, _patch_anthropic):
        transport = _patch_anthropic
        events = _mock_stream_events(model="claude-sonnet-4-5-20250929", input_tokens=200, output_tokens=80)

        from agentmeter.patchers.anthropic import _originals, patch_anthropic
        _originals["create"] = MagicMock(return_value=iter(events))
        patch_anthropic(transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)
        stream = Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100, stream=True)

        received = list(stream)
        assert len(received) == 3  # all events yielded

        event = transport.enqueue.call_args[0][0]
        assert event.provider == "anthropic"
        assert event.model == "claude-sonnet-4-5-20250929"
        assert event.input_tokens == 200
        assert event.output_tokens == 80
