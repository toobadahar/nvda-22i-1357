"""Student-hosted REST API on port 8000 (local inspection only)."""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import Settings
from src.serving import ServingState


def latest_prediction_path(evidence_path: str) -> Path:
    return Path(evidence_path) / "state" / "latest_prediction.json"


def create_app(settings: Settings, state: ServingState) -> FastAPI:
    app = FastAPI(title="NVDA Market Intelligence", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": settings.roll_no}

    @app.get("/ready")
    def ready():
        ok = state.model is not None
        body = {"ready": ok, "model_version": state.status.model_version}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest():
        path = latest_prediction_path(settings.evidence_path)
        if not path.exists():
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                                status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))  # envelope only, never the token

    @app.get("/metrics")
    def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status():
        return state.snapshot()

    return app
