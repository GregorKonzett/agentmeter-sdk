"""Tests for agentmeter.config -- Configuration singleton."""

from agentmeter.config import Config, _global_config


class TestConfig:
    def test_config_defaults(self):
        config = Config()
        assert config.api_key == ""
        assert config.endpoint == "https://api.agentmeter.com"
        assert config.flush_interval == 5.0
        assert config.max_batch_size == 100
        assert config.enabled is True
        assert config.debug is False

    def test_config_update(self):
        config = Config()
        config.update(
            api_key="am_test_123",
            endpoint="https://custom.endpoint.com",
            flush_interval=2.0,
            max_batch_size=50,
            enabled=True,
            debug=True,
        )
        assert config.api_key == "am_test_123"
        assert config.endpoint == "https://custom.endpoint.com"
        assert config.flush_interval == 2.0
        assert config.max_batch_size == 50
        assert config.enabled is True
        assert config.debug is True

    def test_config_update_partial(self):
        config = Config()
        config.update(api_key="am_test_456")
        assert config.api_key == "am_test_456"
        assert config.endpoint == "https://api.agentmeter.com"  # unchanged default

    def test_global_config_is_singleton(self):
        # The module-level _global_config should be a Config instance
        assert isinstance(_global_config, Config)

    def test_config_update_overwrites_previous(self):
        config = Config()
        config.update(api_key="first")
        config.update(api_key="second")
        assert config.api_key == "second"
