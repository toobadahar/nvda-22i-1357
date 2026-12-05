"""Model fitting, shrunk probabilities, walk-forward evaluation and the quality gate."""

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import policy
from src.features import FEATURES, baseline_at

KINDS = ("logreg", "hgb")


def make_estimator(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=policy.LOGREG_C))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05,
                                              l2_regularization=1.0, random_state=0)
    raise ValueError(kind)


def fit(ds: pd.DataFrame, kind: str = "logreg"):
    est = make_estimator(kind)
    y = ds["label"].astype(int)
    if y.nunique() < 2:
        raise ValueError("training labels contain a single class")
    est.fit(ds[FEATURES], y)
    return est


def shrink(p_raw, base, lam: float):
    return np.clip(base + lam * (np.asarray(p_raw) - base), 0.0, 1.0)


def predict_proba(model: dict, features: pd.Series, base: float) -> float:
    """Final probability for one feature row. Falls back to the baseline if features are missing."""
    x = features[FEATURES]
    if x.isna().any():
        return float(base)
    p_raw = model["estimator"].predict_proba(x.to_frame().T.astype(float))[0, 1]
    return float(shrink(p_raw, base, model["shrink"]))


def metrics(y, p, base) -> dict:
    y, p, base = np.asarray(y), np.asarray(p), np.asarray(base)
    out = {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "accuracy": float(((p > 0.5).astype(int) == y).mean()),
        "balanced_accuracy": (float(balanced_accuracy_score(y, (p > 0.5).astype(int)))
                              if len(set(y)) == 2 else None),
        "baseline_brier": float(brier_score_loss(y, base)),
        "coverage": 1.0,
    }
    out["skill_vs_baseline"] = (1 - out["brier"] / out["baseline_brier"]
                                if out["baseline_brier"] > 0 else 0.0)
    return out


def walk_forward(ds: pd.DataFrame, labels: list[dict], kind: str = "logreg") -> pd.DataFrame:
    """Expanding window: to predict rows starting at date d, train only on rows whose label
    matured by d (next_date <= d). Returns per-row raw probability and causal baseline."""
    rows = []
    dates = list(ds.index)
    for start in range(policy.MIN_TRAIN_LABELS, len(dates), policy.WALK_FORWARD_STEP):
        cutoff = dates[start]
        train = ds[ds["next_date"] <= cutoff]
        if len(train) < policy.MIN_TRAIN_LABELS or train["label"].nunique() < 2:
            continue
        est = fit(train, kind)
        block = ds.iloc[start:start + policy.WALK_FORWARD_STEP]
        p_raw = est.predict_proba(block[FEATURES])[:, 1]
        for (d, row), p in zip(block.iterrows(), p_raw, strict=True):
            rows.append({"date": d, "label": int(row["label"]), "p_raw": float(p),
                         "baseline": baseline_at(labels, d)})
    return pd.DataFrame(rows, columns=["date", "label", "p_raw", "baseline"])


def choose_shrink(wf: pd.DataFrame) -> tuple[float, dict]:
    """Pick lambda from the frozen grid by walk-forward Brier; return it with its metrics."""
    best = None
    for lam in policy.SHRINK_GRID:
        m = metrics(wf["label"], shrink(wf["p_raw"], wf["baseline"], lam), wf["baseline"])
        if best is None or m["brier"] < best[1]["brier"] - 1e-12:
            best = (lam, m)
    return best


def holdout_compare(ds: pd.DataFrame, labels: list[dict], kind: str, lam: float,
                    incumbent: dict | None) -> dict | None:
    """Candidate vs incumbent on the most recent GATE_HOLDOUT labelled rows. The candidate is
    refit only on rows matured before the holdout starts. The incumbent may have seen these
    rows in training, which favours it: the comparison is conservative."""
    if incumbent is None or len(ds) <= policy.GATE_HOLDOUT + policy.MIN_TRAIN_LABELS:
        return None
    hold = ds.iloc[-policy.GATE_HOLDOUT:]
    train = ds[ds["next_date"] <= hold.index[0]]
    est = fit(train, kind)
    base = np.array([baseline_at(labels, d) for d in hold.index])
    cand = shrink(est.predict_proba(hold[FEATURES])[:, 1], base, lam)
    inc = np.array([predict_proba(incumbent, row, b) for (_, row), b in zip(hold.iterrows(), base,
                                                                            strict=True)])
    y = hold["label"].to_numpy()
    return {"n": len(hold), "candidate_brier": float(np.mean((cand - y) ** 2)),
            "incumbent_brier": float(np.mean((inc - y) ** 2)),
            "baseline_brier": float(np.mean((base - y) ** 2)),
            "from": str(hold.index[0]), "to": str(hold.index[-1])}


def quality_gate(candidate: dict, holdout: dict | None) -> dict:
    """Fixed promotion criteria. Returns {passed, checks, criteria}."""
    checks = {
        "min_eval": candidate["n"] >= policy.GATE_MIN_EVAL,
        "beats_baseline": candidate["brier"] <= candidate["baseline_brier"] * policy.GATE_MAX_BRIER_RATIO,
        "finite": math.isfinite(candidate["brier"]),
    }
    if holdout is not None:
        checks["not_worse_than_incumbent"] = (
            holdout["candidate_brier"] <= holdout["incumbent_brier"] + policy.GATE_INCUMBENT_TOLERANCE)
    return {"passed": all(checks.values()), "checks": checks,
            "criteria": {"GATE_MIN_EVAL": policy.GATE_MIN_EVAL,
                         "GATE_MAX_BRIER_RATIO": policy.GATE_MAX_BRIER_RATIO,
                         "GATE_INCUMBENT_TOLERANCE": policy.GATE_INCUMBENT_TOLERANCE,
                         "GATE_HOLDOUT": policy.GATE_HOLDOUT}}
