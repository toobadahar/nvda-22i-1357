"""Service entry point.

offline: never contacts the instructor API; trains a model from DATASET_PATH if none is served.
replay:  starts the polling agent automatically in a background thread.
"""

import os
import shutil
import sys
import threading
from pathlib import Path

import httpx
import uvicorn

from src.api import create_app
from src.config import ConfigError, load_settings
from src.registry import Registry
from src.serving import ServingState


def seed_models(models_path: str, seed_path: str = "/app/seed_models") -> None:
    """Copy the image's committed models into an empty models volume (first start only)."""
    if Registry(models_path).index["serving"] is None and Path(seed_path, "registry.json").exists():
        shutil.copytree(seed_path, models_path, dirs_exist_ok=True)


def main() -> None:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(2)
    models_path = os.environ.get("MODELS_PATH", "models")
    seed_models(models_path)
    state = ServingState(models_path, settings.roll_no)
    if state.model is None and not settings.is_replay and Path(settings.dataset_path).exists():
        from src.train import run
        run(settings.dataset_path, models_path, settings.evidence_path)
        state.reload()
    state.update(state="IDLE")
    if settings.is_replay:
        from src.agent import Agent
        http = httpx.Client(base_url=settings.market_api_url, timeout=10)
        agent = Agent(settings, state, http)
        threading.Thread(target=agent.run_forever, args=(threading.Event(),), daemon=True,
                         name="agent").start()
    uvicorn.run(create_app(settings, state), host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
