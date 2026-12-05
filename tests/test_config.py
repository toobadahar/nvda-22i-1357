import pytest

from src.config import ConfigError, load_settings

TOKEN = "secret-token-xyz"


def test_offline_needs_no_credentials():
    s = load_settings({"ROLL_NO": "0123", "DATA_MODE": "offline"})
    assert s.roll_no == "0123"  # leading zero preserved
    assert not s.is_replay
    assert (s.poll_seconds, s.bars_limit) == (5, 750)


def test_replay_missing_credentials_fails_clearly():
    with pytest.raises(ConfigError) as exc:
        load_settings({"ROLL_NO": "22I-0123", "DATA_MODE": "replay"})
    msg = str(exc.value)
    for key in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        assert key in msg


def test_replay_valid_and_token_not_in_repr():
    s = load_settings({
        "ROLL_NO": "22I-0123", "DATA_MODE": "replay",
        "MARKET_API_URL": "https://example.test/", "MARKET_API_TOKEN": TOKEN,
        "SESSION_ID": "demo-01",
    })
    assert s.is_replay and s.market_api_url == "https://example.test"
    assert TOKEN not in repr(s)


@pytest.mark.parametrize("env", [
    {"ROLL_NO": "x", "BARS_LIMIT": "1501"},
    {"ROLL_NO": "x", "POLL_SECONDS": "0"},
    {"ROLL_NO": "x", "DATA_MODE": "live"},
    {"ROLL_NO": "", "DATA_MODE": "offline"},
    {"ROLL_NO": "x", "DATA_MODE": "replay", "MARKET_API_URL": "https://h/v1",
     "MARKET_API_TOKEN": "t", "SESSION_ID": "s"},
])
def test_invalid_values_rejected(env):
    with pytest.raises(ConfigError):
        load_settings(env)


def test_policy_does_not_read_environment():
    import inspect

    import src.policy as policy
    source = inspect.getsource(policy)
    assert "os.environ" not in source and "getenv" not in source
