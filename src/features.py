"""Leakage-safe features: the row for date t uses only bars dated <= t."""

import numpy as np
import pandas as pd

from src import policy
from src.data import make_labels, validate_bars

FEATURES = ["ret_1", "ret_2", "ret_5", "vol_10", "range", "logvol_z"]


def feature_frame(valid_bars: list[dict]) -> pd.DataFrame:
    """One feature row per valid bar (index = date). Uses backward-looking windows only."""
    df = pd.DataFrame(valid_bars).set_index("date").sort_index()
    log_close = np.log(df["close"])
    ret = log_close.diff()
    log_vol = np.log1p(df["volume"].astype(float))
    vol_std = log_vol.rolling(20).std()
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_2"] = ret.shift(1)
    out["ret_5"] = log_close - log_close.shift(5)
    out["vol_10"] = ret.rolling(10).std()
    out["range"] = (df["high"] - df["low"]) / df["close"]
    out["logvol_z"] = ((log_vol - log_vol.rolling(20).mean()) / vol_std).where(vol_std > 0, 0.0)
    return out.replace([np.inf, -np.inf], np.nan)


def baseline_at(labels: list[dict], when: str) -> float:
    """Instructor baseline at date `when`: UP fraction of the last 60 labels already
    matured (next_date <= when), clipped. 0.5 if none."""
    known = [r["label"] for r in labels if r["next_date"] <= when][-policy.BASELINE_WINDOW:]
    if not known:
        return 0.5
    lo, hi = policy.BASELINE_CLIP
    return float(min(hi, max(lo, sum(known) / len(known))))


def build_dataset(bars: list) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Return (labelled feature rows, labels, valid bars). Rows without a label
    (e.g. the final visible row) are excluded."""
    result = validate_bars(bars)
    labels = make_labels(result)
    feats = feature_frame(result.valid) if result.valid else pd.DataFrame(columns=FEATURES)
    lab = pd.DataFrame(labels, columns=["date", "next_date", "label"]).set_index("date")
    ds = feats.join(lab, how="inner").dropna()
    return ds, labels, result.valid
