"""Integration tests -- end-to-end SDK behavior with mocked HTTP."""

import json
import time
from unittest.mock import MagicMock

import responses
import pytest

import agentmeter
from agentmeter.identify import identify


def _mock_openai_response(model="gpt-4o", prompt_tokens=100, completion_tokens=50):
    resp = MagicMock()
    resp.model = model
    resp.usage = MagicMock()
    resp.usage.prompt_tokens = prompt_tokens
    resp.usage.completion_tokens = completion_tokens
    return resp


def _mock_anthropic_response(model="claude-sonnet-4-5-20250929", input_tokens=200, output_tokens=80):
    resp = MagicMock()
    resp.model = model
    resp.usage = MagicMock()
    resp.usage.input_tokens = input_tokens
    resp.usage.output_tokens = output_tokens
    return resp


@pytest.fixture(autouse=True)
def _reset_agentmeter():
    """Reset agentmeter state before/after each test."""
    yield
    agentmeter.shutdown()


class TestEndToEndOpenAI:
    @responses.activate
    def test_sync_openai_call_sends_event(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 1},
            status=202,
        )

        agentmeter.init(api_key="am_test_key")

        # Mock the original create to return a fake response
        from agentmeter.patchers.openai import _originals
        mock_resp = _mock_openai_response(model="gpt-4o", prompt_tokens=1500, completion_tokens=300)
        _originals["chat_create"] = MagicMock(return_value=mock_resp)
        from agentmeter.patchers.openai import patch_openai
        patch_openai(agentmeter._transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)

        with identify(user_id="user_123", session_id="sess_abc"):
            result = Completions.create(client, model="gpt-4o", messages=[])

        assert result is mock_resp

        agentmeter.flush()

        assert len(responses.calls) == 1
        body = json.loads(responses.calls[0].request.body)
        assert len(body) == 1
        event = body[0]
        assert event["provider"] == "openai"
        assert event["model"] == "gpt-4o"
        assert event["input_tokens"] == 1500
        assert event["output_tokens"] == 300
        assert event["user_id_tag"] == "user_123"
        assert event["session_id_tag"] == "sess_abc"
        assert event["sdk_version"] == "0.1.0"


class TestEndToEndAnthropic:
    @responses.activate
    def test_sync_anthropic_call_sends_event(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 1},
            status=202,
        )

        agentmeter.init(api_key="am_test_key")

        from agentmeter.patchers.anthropic import _originals
        mock_resp = _mock_anthropic_response()
        _originals["create"] = MagicMock(return_value=mock_resp)
        from agentmeter.patchers.anthropic import patch_anthropic
        patch_anthropic(agentmeter._transport)

        from anthropic.resources.messages import Messages
        client = MagicMock(spec=Messages)
        result = Messages.create(client, model="claude-sonnet-4-5-20250929", messages=[], max_tokens=100)

        assert result is mock_resp

        agentmeter.flush()

        assert len(responses.calls) == 1
        body = json.loads(responses.calls[0].request.body)
        event = body[0]
        assert event["provider"] == "anthropic"
        assert event["input_tokens"] == 200
        assert event["output_tokens"] == 80


class TestBatching:
    @responses.activate
    def test_multiple_calls_batch_correctly(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 3},
            status=202,
        )
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 2},
            status=202,
        )

        agentmeter.init(api_key="am_test_key", max_batch_size=3)

        from agentmeter.patchers.openai import _originals, patch_openai
        _originals["chat_create"] = MagicMock(return_value=_mock_openai_response())
        patch_openai(agentmeter._transport)

        from openai.resources.chat.completions import Completions
        client = MagicMock(spec=Completions)

        for _ in range(5):
            Completions.create(client, model="gpt-4o", messages=[])

        # First batch of 3 should be sent by auto-flush trigger
        time.sleep(0.2)

        # Flush remaining
        agentmeter.flush()

        total_events = sum(
            len(json.loads(c.request.body)) for c in responses.calls
        )
        assert total_events == 5


class TestDisabledMode:
    def test_disabled_sdk_does_not_interfere(self):
        agentmeter.init(api_key="am_test_key", enabled=False)

        # OpenAI should work normally without any patching
        from openai.resources.chat.completions import Completions
        from agentmeter.patchers.openai import _originals

        # _originals should be empty since we didn't patch
        assert len(_originals) == 0
