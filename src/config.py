"""Runtime configuration from environment variables (connection settings only)."""

import os
from dataclasses import dataclass, field
from typing import Mapping

MODES = ("offline", "replay")


class ConfigError(ValueError):
    """Raised when the environment cannot produce a valid configuration."""


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: str
    market_api_url: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: str
    market_api_token: str = field(default="", repr=False)
    slack_webhook_url: str = field(default="", repr=False)

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"


def _int(env: Mapping[str, str], key: str, default: int, lo: int, hi: int, errors: list[str]) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        errors.append(f"{key} must be an integer, got {raw!r}")
        return default
    if not lo <= value <= hi:
        errors.append(f"{key} must be between {lo} and {hi}, got {value}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    errors: list[str] = []

    roll_no = env.get("ROLL_NO", "").strip()
    if not roll_no:
        errors.append("ROLL_NO is required")

    mode = env.get("DATA_MODE", "offline").strip().lower() or "offline"
    if mode not in MODES:
        errors.append(f"DATA_MODE must be one of {MODES}, got {mode!r}")

    url = env.get("MARKET_API_URL", "").strip().rstrip("/")
    token = env.get("MARKET_API_TOKEN", "").strip()
    session_id = env.get("SESSION_ID", "").strip()

    if mode == "replay":
        missing = [k for k, v in (("MARKET_API_URL", url), ("MARKET_API_TOKEN", token),
                                  ("SESSION_ID", session_id)) if not v]
        if missing:
            errors.append(f"replay mode requires {', '.join(missing)}")
        if url and not url.startswith(("http://", "https://")):
            errors.append("MARKET_API_URL must start with http:// or https://")
        if url.endswith("/v1"):
            errors.append("MARKET_API_URL must be the base URL without /v1")

    poll = _int(env, "POLL_SECONDS", 5, 1, 3600, errors)
    limit = _int(env, "BARS_LIMIT", 750, 1, 1500, errors)

    if errors:
        raise ConfigError("invalid configuration: " + "; ".join(errors))

    return Settings(
        roll_no=roll_no,
        data_mode=mode,
        dataset_path=env.get("DATASET_PATH", "/data/nvda.csv").strip(),
        market_api_url=url,
        session_id=session_id,
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=env.get("EVIDENCE_PATH", "/evidence").strip(),
        market_api_token=token,
        slack_webhook_url=env.get("SLACK_WEBHOOK_URL", "").strip(),
    )
