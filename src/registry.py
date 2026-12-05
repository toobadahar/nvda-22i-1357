"""Versioned model store with a serving pointer, previous-model fallback and atomic promote/rollback."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index_path = self.root / "registry.json"
        if self.index_path.exists():
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        else:
            self.index = {"serving": None, "previous": None, "versions": {}, "promotions": []}

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.index, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)  # atomic on POSIX

    def next_version(self) -> str:
        return f"nvda-v{len(self.index['versions']) + 1}"

    def register(self, version: str, model: dict, manifest: dict) -> dict:
        vdir = self.root / version
        vdir.mkdir(parents=True, exist_ok=False)
        path = vdir / "model.joblib"
        joblib.dump(model, path)
        manifest = {**manifest, "model_version": version, "model_path": str(path),
                    "model_sha256": sha256_file(path), "registered_at": _now()}
        (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.index["versions"][version] = manifest
        self._save()
        return manifest

    def manifest(self, version: str | None) -> dict | None:
        return self.index["versions"].get(version) if version else None

    def promote(self, version: str, reason: str) -> dict:
        old = self.index["serving"]
        record = {"at": _now(), "action": "PROMOTE", "reason": reason,
                  "old_version": old, "old_sha256": (self.manifest(old) or {}).get("model_sha256"),
                  "new_version": version, "new_sha256": self.manifest(version)["model_sha256"]}
        self.index["previous"], self.index["serving"] = old, version
        self.index["promotions"].append(record)
        self._save()
        return record

    def rollback(self, reason: str) -> dict:
        prev = self.index["previous"]
        if prev is None:
            raise RuntimeError("no previous model to roll back to")
        record = {"at": _now(), "action": "ROLLBACK", "reason": reason,
                  "old_version": self.index["serving"], "new_version": prev}
        self.index["serving"], self.index["previous"] = prev, None
        self.index["promotions"].append(record)
        self._save()
        return record

    def _load(self, version: str | None):
        m = self.manifest(version)
        if not m:
            return None
        path = self.root / version / "model.joblib"  # relative to the registry: survives moves
        if not path.exists() or sha256_file(path) != m["model_sha256"]:
            return None
        return joblib.load(path), m

    def load_serving(self):
        """(model, manifest) for the serving version; falls back to previous if the
        serving artifact is missing or corrupted; (None, None) if neither loads."""
        for version in (self.index["serving"], self.index["previous"]):
            loaded = self._load(version)
            if loaded:
                return loaded
        return None, None
