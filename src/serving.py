"""In-process holder for the serving model and the agent's status snapshot."""

import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone

from src import metrics
from src.registry import Registry

# Agent states (documented in README): STARTING, IDLE, WAITING, PROCESSING, RETRAINING,
# FINISHED, ERROR. Actions use the README action enum (FETCH, VALIDATE, DRIFT_CHECK, ...).


@dataclass
class AgentStatus:
    roll_no: str
    last_event_id: str | None = None
    state: str = "STARTING"
    last_action: str | None = None
    model_version: str | None = None
    drift_detected: bool = False
    last_receipt_id: str | None = None


class ServingState:
    def __init__(self, models_path: str, roll_no: str):
        self.models_path = models_path
        self.status = AgentStatus(roll_no=roll_no)
        self.model = None
        self.manifest = None
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> bool:
        """(Re)load the serving model from the registry; True if a model is available."""
        model, manifest = Registry(self.models_path).load_serving()
        with self._lock:
            self.model, self.manifest = model, manifest
            self.status.model_version = manifest["model_version"] if manifest else None
        metrics.MODEL_INFO.clear()
        if manifest:
            metrics.MODEL_INFO.labels(model_version=manifest["model_version"]).set(1)
            tt = datetime.combine(date.fromisoformat(manifest["trained_through"]),
                                  datetime.min.time(), timezone.utc)
            metrics.MODEL_TRAINED_THROUGH.set(tt.timestamp())
        return model is not None

    def update(self, **fields) -> None:
        with self._lock:
            for k, v in fields.items():
                setattr(self.status, k, v)

    def snapshot(self) -> dict:
        with self._lock:
            return asdict(self.status)
