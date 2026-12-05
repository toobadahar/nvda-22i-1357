"""Service entry point: validate config, load the model, serve the API on port 8000."""

import os
import sys

import uvicorn

from src.api import create_app
from src.config import ConfigError, load_settings
from src.serving import ServingState


def main() -> None:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(2)
    state = ServingState(os.environ.get("MODELS_PATH", "models"), settings.roll_no)
    state.update(state="IDLE")
    uvicorn.run(create_app(settings, state), host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
