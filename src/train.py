"""Train, evaluate walk-forward, log to MLflow, register, gate and (maybe) promote.

Usage: python -m src.train [--data data/nvda.csv] [--models models] [--evidence evidence]
The agent calls train_and_register() for automatic retraining.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from src import policy
from src.data import data_sha256, load_csv
from src.features import build_dataset
from src.model import KINDS, choose_shrink, fit, holdout_compare, quality_gate, walk_forward
from src.registry import Registry


def dvc_revision(data_path: str | None) -> dict:
    """md5 recorded in the .dvc pointer and the current git commit, when available."""
    rev = {"dvc_md5": None, "git_commit": None}
    pointer = Path(str(data_path) + ".dvc") if data_path else None
    if pointer and pointer.exists():
        for line in pointer.read_text(encoding="utf-8").splitlines():
            if "md5:" in line:
                rev["dvc_md5"] = line.split("md5:")[1].strip()
                break
    try:
        rev["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                           text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return rev


def train_candidate(bars: list):
    """Return (model, report, ds, labels). model is None when data is insufficient."""
    ds, labels, valid = build_dataset(bars)
    report = {"labelled_rows": len(ds), "as_of": valid[-1]["date"] if valid else None}
    need = policy.MIN_TRAIN_LABELS + policy.GATE_MIN_EVAL
    if len(ds) < need:
        report["blocked"] = f"insufficient labelled rows: {len(ds)} < {need}"
        return None, report, ds, labels
    evals = {}
    for kind in KINDS:
        lam, m = choose_shrink(walk_forward(ds, labels, kind))
        evals[kind] = {"shrink": lam, **m}
    kind = min(evals, key=lambda k: evals[k]["brier"])
    model = {"kind": kind, "shrink": evals[kind]["shrink"], "estimator": fit(ds, kind)}
    report.update({"chosen": kind, "evaluation": evals, "metrics": evals[kind],
                   "trained_through": max(ds["next_date"])})  # latest date used, labels included
    return model, report, ds, labels


def train_and_register(bars: list, models: str, evidence: str, data_ref: dict, reason: str) -> dict:
    model, report, ds, labels = train_candidate(bars)
    if model is None:
        return {"blocked": True, "report": report}
    registry = Registry(models)
    incumbent_model, incumbent_manifest = registry.load_serving()
    holdout = holdout_compare(ds, labels, model["kind"], model["shrink"], incumbent_model)
    gate = quality_gate(report["metrics"], holdout)
    manifest = {"trained_through": report["trained_through"], "as_of": report["as_of"],
                "data_sha256": data_sha256(bars), **data_ref,
                "kind": model["kind"], "shrink": model["shrink"],
                "validation_metrics": report["metrics"], "evaluation": report["evaluation"],
                "holdout": holdout, "gate": gate, "reason": reason}
    version = registry.next_version()

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # file store kept on purpose (D12)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("nvda-direction")
    with mlflow.start_run(run_name=version) as mlrun:
        mlflow.log_params({"kind": model["kind"], "shrink": model["shrink"], "reason": reason,
                           "logreg_C": policy.LOGREG_C, "min_train": policy.MIN_TRAIN_LABELS,
                           "wf_step": policy.WALK_FORWARD_STEP, "data_sha256": manifest["data_sha256"],
                           "dvc_md5": manifest.get("dvc_md5"), "git_commit": manifest.get("git_commit"),
                           "trained_through": manifest["trained_through"]})
        for kind, m in report["evaluation"].items():
            mlflow.log_metrics({f"{kind}_{k}": v for k, v in m.items()
                                if isinstance(v, (int, float)) and v is not None})
        if holdout:
            mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout.items() if isinstance(v, float)})
        mlflow.log_metric("gate_passed", int(gate["passed"]))
        manifest["mlflow_run_id"] = mlrun.info.run_id
        manifest = registry.register(version, model, manifest)
        mlflow.log_artifact(manifest["model_path"], artifact_path="model")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.json"
            p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(p))

    decision = {"blocked": False, "version": version, "gate": gate, "promoted": gate["passed"],
                "report": report, "candidate": manifest, "incumbent": incumbent_manifest}
    if gate["passed"]:
        decision["promotion"] = registry.promote(version, reason)
    serving = registry.manifest(registry.index["serving"])
    Path(evidence).mkdir(parents=True, exist_ok=True)
    (Path(evidence) / "model_manifest.json").write_text(json.dumps(
        {"serving": serving, "last_training": {k: decision[k] for k in ("version", "gate", "promoted")},
         "promotions": registry.index["promotions"]}, indent=2), encoding="utf-8")
    return decision


def run(data: str, models: str, evidence: str) -> dict:
    d = train_and_register(load_csv(data), models, evidence,
                           {"data_path": data, **dvc_revision(data)}, "manual make train")
    if d["blocked"]:
        print(json.dumps(d["report"], indent=2))
        return d
    summary = {"version": d["version"], "chosen": d["report"]["chosen"],
               "metrics": d["report"]["metrics"], "holdout": d["candidate"]["holdout"],
               "gate": d["gate"]["passed"], "serving": Registry(models).index["serving"],
               "mlflow_run_id": d["candidate"]["mlflow_run_id"]}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--models", default=os.environ.get("MODELS_PATH", "models"))
    ap.add_argument("--evidence", default=os.environ.get("EVIDENCE_PATH", "evidence"))
    a = ap.parse_args()
    run(a.data, a.models, a.evidence)
