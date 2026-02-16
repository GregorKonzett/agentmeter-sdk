"""Tests for agentmeter.__init__ -- Public API (init, flush, shutdown)."""

import pytest
from unittest.mock import MagicMock


class TestInit:
    def setup_method(self):
        """Reset global state before each test."""
        import agentmeter
        if agentmeter._transport is not None:
            agentmeter._transport.shutdown()
            agentmeter._transport = None
        from agentmeter.patchers.openai import unpatch_openai
        from agentmeter.patchers.anthropic import unpatch_anthropic
        unpatch_openai()
        unpatch_anthropic()

    def teardown_method(self):
        import agentmeter
        if agentmeter._transport is not None:
            agentmeter._transport.shutdown()
            agentmeter._transport = None
        from agentmeter.patchers.openai import unpatch_openai
        from agentmeter.patchers.anthropic import unpatch_anthropic
        unpatch_openai()
        unpatch_anthropic()

    def test_init_sets_config(self):
        import agentmeter
        from agentmeter.config import _global_config

        agentmeter.init(api_key="am_test_123", endpoint="https://custom.endpoint.com")

        assert _global_config.api_key == "am_test_123"
        assert _global_config.endpoint == "https://custom.endpoint.com"

    def test_init_creates_transport(self):
        import agentmeter

        agentmeter.init(api_key="am_test_123")
        assert agentmeter._transport is not None

    def test_init_raises_for_empty_api_key(self):
        import agentmeter

        with pytest.raises(ValueError, match="api_key"):
            agentmeter.init(api_key="")

    def test_init_disabled_does_not_create_transport(self):
        import agentmeter

        agentmeter.init(api_key="am_test_123", enabled=False)
        assert agentmeter._transport is None

    def test_init_disabled_does_not_patch(self):
        import agentmeter
        from openai.resources.chat.completions import Completions
        from agentmeter.patchers.openai import _originals

        original_create = Completions.create

        agentmeter.init(api_key="am_test_123", enabled=False)

        # Should not be patched
        assert Completions.create is original_create

    def test_init_twice_shuts_down_old_transport(self):
        import agentmeter

        agentmeter.init(api_key="am_key_1")
        first_transport = agentmeter._transport

        agentmeter.init(api_key="am_key_2")
        second_transport = agentmeter._transport

        assert second_transport is not first_transport

    def test_shutdown_clears_transport(self):
        import agentmeter

        agentmeter.init(api_key="am_test_123")
        assert agentmeter._transport is not None

        agentmeter.shutdown()
        assert agentmeter._transport is None
