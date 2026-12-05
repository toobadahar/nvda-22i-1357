"""Data drift (two-sample KS on recent vs reference window) and performance drift
(rolling Brier vs baseline on matured labels only). Thresholds live in src.policy."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import policy


def drift_series(valid_bars: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(valid_bars).set_index("date").sort_index()
    out = pd.DataFrame(index=df.index)
    out["abs_ret"] = np.log(df["close"]).diff().abs()           # volatility
    out["log_volume"] = np.log1p(df["volume"].astype(float))     # activity
    out["range"] = (df["high"] - df["low"]) / df["close"]        # intraday range
    return out.dropna()


def data_drift(valid_bars: list[dict]) -> dict:
    ref_n, cur_n = policy.DRIFT_REFERENCE_WINDOW, policy.DRIFT_CURRENT_WINDOW
    base = {"statistic": None, "p_value": None, "threshold_p_value": policy.DRIFT_P_VALUE,
            "window": {"reference": ref_n, "current": cur_n}, "method": "ks_2samp"}
    s = drift_series(valid_bars) if len(valid_bars) > 1 else pd.DataFrame()
    if len(s) < ref_n + cur_n:
        return {**base, "result": "INSUFFICIENT_SAMPLES", "detected": False, "n": len(s)}
    ref, cur = s.iloc[-(ref_n + cur_n):-cur_n], s.iloc[-cur_n:]
    per = {}
    for col in s.columns:
        r = ks_2samp(ref[col], cur[col])
        per[col] = {"statistic": round(float(r.statistic), 4), "p_value": float(r.pvalue)}
    worst = min(per.values(), key=lambda x: x["p_value"])
    detected = worst["p_value"] < policy.DRIFT_P_VALUE
    return {**base, "statistic": worst["statistic"], "p_value": worst["p_value"],
            "per_feature": per, "detected": detected,
            "result": "DETECTED" if detected else "OK",
            "current_from": str(cur.index[0]), "current_to": str(cur.index[-1])}


def performance_drift(matured: list[dict]) -> dict:
    """matured: [{"y", "p", "baseline"}] for PREDICTED records whose label is known."""
    recent = matured[-policy.PERF_WINDOW:]
    base = {"window": policy.PERF_WINDOW, "min_samples": policy.PERF_MIN_SAMPLES,
            "ratio_threshold": policy.PERF_BRIER_RATIO, "n": len(recent)}
    if len(recent) < policy.PERF_MIN_SAMPLES:
        return {**base, "result": "INSUFFICIENT_SAMPLES", "detected": False}
    y = np.array([r["y"] for r in recent])
    model = float(np.mean((np.array([r["p"] for r in recent]) - y) ** 2))
    baseline = float(np.mean((np.array([r["baseline"] for r in recent]) - y) ** 2))
    detected = model > baseline * policy.PERF_BRIER_RATIO
    return {**base, "model_brier": model, "baseline_brier": baseline, "detected": detected,
            "result": "DETECTED" if detected else "OK"}
