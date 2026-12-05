"""Train, evaluate walk-forward, log to MLflow, register, gate and (maybe) promote.

Usage: python -m src.train [--data data/nvda.csv] [--models models] [--evidence evidence]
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
from src.model import KINDS, choose_shrink, fit, quality_gate, walk_forward
from src.registry import Registry


def dvc_revision(data_path: str) -> dict:
    """md5 recorded in the .dvc pointer and the current git commit, when available."""
    rev = {"dvc_md5": None, "git_commit": None}
    pointer = Path(str(data_path) + ".dvc")
    if pointer.exists():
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


def train_candidate(bars: list) -> tuple[dict | None, dict]:
    """Return (model, report). model is None when data is insufficient."""
    ds, labels, valid = build_dataset(bars)
    report = {"labelled_rows": len(ds), "as_of": valid[-1]["date"] if valid else None}
    if len(ds) < policy.MIN_TRAIN_LABELS + policy.GATE_MIN_EVAL:
        report["blocked"] = (f"insufficient labelled rows: {len(ds)} < "
                             f"{policy.MIN_TRAIN_LABELS + policy.GATE_MIN_EVAL}")
        return None, report
    evals = {}
    for kind in KINDS:
        lam, m = choose_shrink(walk_forward(ds, labels, kind))
        evals[kind] = {"shrink": lam, **m}
    kind = min(evals, key=lambda k: evals[k]["brier"])
    model = {"kind": kind, "shrink": evals[kind]["shrink"], "estimator": fit(ds, kind)}
    report.update({
        "chosen": kind, "evaluation": evals, "metrics": evals[kind],
        "trained_through": max(ds["next_date"]),  # latest date used, labels included
    })
    return model, report


def run(data: str, models: str, evidence: str) -> dict:
    bars = load_csv(data)
    model, report = train_candidate(bars)
    registry = Registry(models)
    if model is None:
        print(json.dumps(report, indent=2))
        return report
    manifest = {"trained_through": report["trained_through"], "as_of": report["as_of"],
                "data_sha256": data_sha256(bars), "data_path": data, **dvc_revision(data),
                "kind": model["kind"], "shrink": model["shrink"],
                "validation_metrics": report["metrics"], "evaluation": report["evaluation"]}
    incumbent = registry.manifest(registry.index["serving"])
    gate = quality_gate(report["metrics"], incumbent and incumbent["validation_metrics"])
    version = registry.next_version()

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # file store kept on purpose (D11)
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("nvda-direction")
    with mlflow.start_run(run_name=version) as mlrun:
        mlflow.log_params({"kind": model["kind"], "shrink": model["shrink"],
                           "logreg_C": policy.LOGREG_C, "min_train": policy.MIN_TRAIN_LABELS,
                           "wf_step": policy.WALK_FORWARD_STEP, "data_sha256": manifest["data_sha256"],
                           "dvc_md5": manifest["dvc_md5"], "git_commit": manifest["git_commit"],
                           "trained_through": manifest["trained_through"]})
        for kind, m in report["evaluation"].items():
            mlflow.log_metrics({f"{kind}_{k}": v for k, v in m.items()
                                if isinstance(v, (int, float)) and v is not None})
        mlflow.log_metric("gate_passed", int(gate["passed"]))
        manifest["mlflow_run_id"] = mlrun.info.run_id
        manifest = registry.register(version, model, manifest)
        mlflow.log_artifact(manifest["model_path"], artifact_path="model")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.json"
            p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(p))

    decision = {"version": version, "gate": gate}
    if gate["passed"]:
        decision["promotion"] = registry.promote(version, "initial/retrain quality gate passed")
    else:
        decision["rejected"] = True
    serving = registry.manifest(registry.index["serving"])
    Path(evidence).mkdir(parents=True, exist_ok=True)
    (Path(evidence) / "model_manifest.json").write_text(
        json.dumps({"serving": serving, "last_training": decision}, indent=2), encoding="utf-8")
    summary = {"version": version, "chosen": model["kind"], "metrics": report["metrics"],
               "gate": gate["passed"], "serving": registry.index["serving"],
               "mlflow_run_id": manifest["mlflow_run_id"]}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--models", default=os.environ.get("MODELS_PATH", "models"))
    ap.add_argument("--evidence", default=os.environ.get("EVIDENCE_PATH", "evidence"))
    a = ap.parse_args()
    run(a.data, a.models, a.evidence)
