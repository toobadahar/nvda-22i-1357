import numpy as np
import pandas as pd

from src import policy
from src.features import FEATURES, baseline_at, build_dataset, feature_frame
from src.model import metrics, predict_proba, quality_gate
from src.registry import Registry
from src.train import train_candidate


def synthetic_bars(n=450, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", periods=n).strftime("%Y-%m-%d")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    bars = []
    for d, c in zip(dates, close, strict=True):
        o = c * (1 + rng.normal(0, 0.005))
        bars.append({"date": d, "open": round(float(o), 4),
                     "high": round(float(max(o, c) * 1.01), 4),
                     "low": round(float(min(o, c) * 0.99), 4),
                     "close": round(float(c), 4), "volume": int(rng.integers(1e6, 5e6))})
    return bars


def test_features_do_not_use_future_rows():
    bars = synthetic_bars(120)
    base = feature_frame(bars)
    future_changed = bars[:80] + [{**b, "close": b["close"] * 3, "high": b["high"] * 3,
                                    "volume": b["volume"] * 10} for b in bars[80:]]
    perturbed = feature_frame(future_changed)
    pd.testing.assert_frame_equal(base.iloc[:80], perturbed.iloc[:80])


def test_final_row_is_unlabelled_and_trained_through_le_as_of():
    bars = synthetic_bars()
    ds, labels, valid = build_dataset(bars)
    assert valid[-1]["date"] not in ds.index
    model, report, _, _ = train_candidate(bars)
    assert model is not None
    assert report["trained_through"] <= report["as_of"]
    assert report["trained_through"] == valid[-1]["date"]


def test_baseline_is_causal_and_clipped():
    labels = [{"date": f"d{i:03d}", "next_date": f"d{i + 1:03d}", "label": 1} for i in range(100)]
    assert baseline_at(labels, "d050") == policy.BASELINE_CLIP[1]
    assert baseline_at(labels, "d000") == 0.5  # nothing matured yet


def test_insufficient_data_is_blocked():
    model, report, _, _ = train_candidate(synthetic_bars(200))
    assert model is None and "insufficient" in report["blocked"]


def test_walk_forward_report_and_probability_range():
    model, report, _, _ = train_candidate(synthetic_bars())
    m = report["metrics"]
    for key in ("brier", "log_loss", "accuracy", "balanced_accuracy", "baseline_brier"):
        assert key in m
    assert model["shrink"] in policy.SHRINK_GRID
    ds, labels, _ = build_dataset(synthetic_bars())
    p = predict_proba(model, ds.iloc[-1], baseline_at(labels, ds.index[-1]))
    assert 0.0 <= p <= 1.0


def test_missing_features_fall_back_to_baseline():
    model, _, _, _ = train_candidate(synthetic_bars())
    row = pd.Series({f: np.nan for f in FEATURES})
    assert predict_proba(model, row, 0.54) == 0.54


def test_gate_rejects_worse_than_baseline_and_incumbent():
    good = metrics([1, 0] * 60, [0.6, 0.4] * 60, [0.5] * 120)
    bad = metrics([1, 0] * 60, [0.4, 0.6] * 60, [0.5] * 120)
    assert quality_gate(good, None)["passed"]
    assert not quality_gate(bad, None)["passed"]
    assert not quality_gate(good, {"candidate_brier": 0.25, "incumbent_brier": 0.24})["passed"]
    assert quality_gate(good, {"candidate_brier": 0.24, "incumbent_brier": 0.25})["passed"]


def test_registry_promote_reload_fallback_and_rollback(tmp_path):
    reg = Registry(tmp_path)
    m1 = reg.register(reg.next_version(), {"w": 1}, {"validation_metrics": {}})
    reg.promote(m1["model_version"], "first")
    m2 = reg.register(reg.next_version(), {"w": 2}, {"validation_metrics": {}})
    rec = reg.promote(m2["model_version"], "better")
    assert rec["old_version"] == "nvda-v1" and rec["new_sha256"] == m2["model_sha256"]

    reloaded = Registry(tmp_path)  # restart
    model, manifest = reloaded.load_serving()
    assert model == {"w": 2} and manifest["model_version"] == "nvda-v2"

    (tmp_path / "nvda-v2" / "model.joblib").write_bytes(b"corrupt")
    model, manifest = Registry(tmp_path).load_serving()
    assert model == {"w": 1}  # falls back to previous

    moved = tmp_path.parent / "moved_registry"
    tmp_path.rename(moved)  # e.g. copied into a container at another path
    assert Registry(moved).load_serving()[0] == {"w": 1}
    reloaded = Registry(moved)
    tmp_path = moved

    reloaded.rollback("manual test")
    assert Registry(tmp_path).index["serving"] == "nvda-v1"
