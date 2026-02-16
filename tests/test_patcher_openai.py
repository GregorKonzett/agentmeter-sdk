"""Tests for agentmeter.patchers.openai -- OpenAI monkey-patcher."""

import time
from unittest.mock import MagicMock, AsyncMock, patch

import pytest

from agentmeter.types import Event
from agentmeter.transport import BatchTransport
from agentmeter.identify import identify


# ---------------------------------------------------------------------------
# Helpers: mock OpenAI response objects
# ---------------------------------------------------------------------------

def _mock_usage(prompt_tokens=100, completion_tokens=50):
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    return usage


def _mock_chat_response(model="gpt-4o", prompt_tokens=100, completion_tokens=50):
    resp = MagicMock()
    resp.model = model
    resp.usage = _mock_usage(prompt_tokens, completion_tokens)
    return resp


def _mock_stream_chunks(model="gpt-4o", prompt_tokens=100, completion_tokens=50):
    """Create mock streaming chunks. Final chunk has usage."""
    chunk1 = MagicMock()
    chunk1.model = model
    chunk1.usage = None
    chunk1.choices = [MagicMock()]

    chunk2 = MagicMock()
    chunk2.model = model
    chunk2.usage = _mock_usage(prompt_tokens, completion_tokens)
    chunk2.choices = []

    return [chunk1, chunk2]


# ---------------------------------------------------------------------------
# Fixture: patch and unpatch around each test
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _patch_openai():
    """Setup: patch openai. Teardown: unpatch."""
    from agentmeter.patchers.openai import patch_openai, unpatch_openai

    transport = MagicMock(spec=BatchTransport)
    transport.enqueue = MagicMock()
    patch_openai(transport)
    yield transport
    unpatch_openai()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPatchingWraps:
    def test_completions_create_is_wrapped(self):
        from openai.resources.chat.completions import Completions
        # After patching, create should be different from original
        from agentmeter.patchers.openai import _originals
        assert Completions.create is not _originals.get("chat_create")

    def test_unpatch_restores_original(self):
        from openai.resources.chat.completions import Completions
        from agentmeter.patchers.openai import _originals, unpatch_openai

        original = _originals["chat_create"]
        unpatch_openai()
        assert Completions.create is original


class TestSyncCapture:
    def test_captures_tokens_from_sync_response(self, _patch_openai):
        transport = _patch_openai
        mock_response = _mock_chat_response(model="gpt-4o", prompt_tokens=100, completion_tokens=50)

        from openai.resources.chat.completions import Completions
        from agentmeter.patchers.openai import _originals
        _originals["chat_create"] = MagicMock(return_value=mock_response)

        # Re-patch with the new original
        from agentmeter.patchers.openai import patch_openai
        patch_openai(transport)

        # Create a mock client instance
        client = MagicMock(spec=Completions)

        # Call the patched method
        result = Completions.create(client, model="gpt-4o", messages=[{"role": "user", "content": "hi"}])

        # Verify original response returned unmodified
        assert result is mock_response

        # Verify event was enqueued
        assert transport.enqueue.called
        event = transport.enqueue.call_args[0][0]
        assert isinstance(event, Event)
        assert event.provider == "openai"
        assert event.model == "gpt-4o"
        assert event.input_tokens == 100
        assert event.output_tokens == 50

    def test_captures_latency(self, _patch_openai):
        transport = _patch_openai

        def slow_create(self, *args, **kwargs):
            time.sleep(0.1)
            return _mock_chat_response()

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = slow_create
        patch_openai(transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)
        Completions.create(client, model="gpt-4o", messages=[])

        event = transport.enqueue.call_args[0][0]
        assert event.latency_ms >= 80  # at least ~100ms minus some tolerance

    def test_preserves_exception(self, _patch_openai):
        transport = _patch_openai
        import openai

        def failing_create(self, *args, **kwargs):
            raise openai.RateLimitError(
                message="rate limited",
                response=MagicMock(status_code=429, headers={}),
                body=None,
            )

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = failing_create
        patch_openai(transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)

        with pytest.raises(openai.RateLimitError):
            Completions.create(client, model="gpt-4o", messages=[])

        assert not transport.enqueue.called

    def test_uses_identify_context(self, _patch_openai):
        transport = _patch_openai
        mock_response = _mock_chat_response()

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = MagicMock(return_value=mock_response)
        patch_openai(transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)

        with identify(user_id="u_42", session_id="s_7"):
            Completions.create(client, model="gpt-4o", messages=[])

        event = transport.enqueue.call_args[0][0]
        assert event.user_id_tag == "u_42"
        assert event.session_id_tag == "s_7"

    def test_no_identify_context_has_null_user(self, _patch_openai):
        transport = _patch_openai
        mock_response = _mock_chat_response()

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = MagicMock(return_value=mock_response)
        patch_openai(transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)
        Completions.create(client, model="gpt-4o", messages=[])

        event = transport.enqueue.call_args[0][0]
        assert event.user_id_tag is None
        assert event.session_id_tag is None


class TestAsyncCapture:
    @pytest.mark.asyncio
    async def test_captures_tokens_from_async_response(self, _patch_openai):
        transport = _patch_openai
        mock_response = _mock_chat_response(model="gpt-4o", prompt_tokens=200, completion_tokens=80)

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_async_create"] = AsyncMock(return_value=mock_response)
        patch_openai(transport)

        from openai.resources.chat.completions import AsyncCompletions
        client = MagicMock(spec=AsyncCompletions)
        result = await AsyncCompletions.create(client, model="gpt-4o", messages=[])

        assert result is mock_response
        event = transport.enqueue.call_args[0][0]
        assert event.input_tokens == 200
        assert event.output_tokens == 80
        assert event.provider == "openai"


class TestStreaming:
    def test_streaming_captures_usage_from_final_chunk(self, _patch_openai):
        transport = _patch_openai
        chunks = _mock_stream_chunks(model="gpt-4o", prompt_tokens=150, completion_tokens=60)

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = MagicMock(return_value=iter(chunks))
        patch_openai(transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)
        stream = Completions.create(client, model="gpt-4o", messages=[], stream=True)

        # Consume all chunks
        received = list(stream)
        assert len(received) == 2  # both chunks yielded

        event = transport.enqueue.call_args[0][0]
        assert event.input_tokens == 150
        assert event.output_tokens == 60
