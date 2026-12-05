import hashlib
import json

import pytest

from src.data import (HistoryStore, canonical_json, data_sha256, load_csv, make_labels,
                      merge_snapshot, quality_report, validate_bars)


def bar(d, o=10.0, h=12.0, lo=9.0, c=11.0, v=1000):
    return {"date": d, "open": o, "high": h, "low": lo, "close": c, "volume": v}


CLEAN = [bar("2025-03-05", c=10.0), bar("2025-03-06", c=11.0),
         bar("2025-03-07", c=11.0), bar("2025-03-10", c=10.5)]


def test_clean_bars_all_valid():
    r = validate_bars(CLEAN)
    assert r.ok and len(r.valid) == 4


@pytest.mark.parametrize("broken, reason", [
    (bar("2025-03-06", c=None), "NULL_CLOSE"),
    (bar("2025-03-06", v=-5), "NEGATIVE_VOLUME"),
    (bar("2025-03-06", v=10.5), "FRACTIONAL_VOLUME"),
    (bar("2025-03-06", o=0.0), "NON_POSITIVE_OPEN"),
    (bar("2025-03-06", h=10.5, c=11.0), "OHLC_INCONSISTENT"),
    (bar("2025-02-30"), "INVALID_DATE"),
    (bar("2025-03-06", c=float("nan")), "NON_NUMERIC_CLOSE"),
    (bar("2025-03-06", c="11"), "NON_NUMERIC_CLOSE"),
    ({"date": "2025-03-06", "open": 1.0}, "MISSING_CLOSE"),
])
def test_malformed_bar_is_quarantined(broken, reason):
    r = validate_bars([bar("2025-03-05"), broken])
    assert len(r.valid) == 1
    assert reason in r.quarantined[0].reasons


def test_duplicate_date_quarantines_every_copy():
    r = validate_bars([bar("2025-03-05"), bar("2025-03-06", c=11.0), bar("2025-03-06", c=11.5)])
    assert [b["date"] for b in r.valid] == ["2025-03-05"]
    assert len(r.quarantined) == 2 and "2025-03-06" in r.bad_dates


def test_volume_zero_allowed():
    assert validate_bars([bar("2025-03-05", v=0)]).ok


def test_labels_ties_are_down_and_last_row_unlabelled():
    rows = make_labels(validate_bars(CLEAN))
    assert [(r["date"], r["label"]) for r in rows] == [
        ("2025-03-05", 1), ("2025-03-06", 0), ("2025-03-07", 0)]
    assert rows[-1]["next_date"] == "2025-03-10"


def test_labels_never_skip_a_quarantined_session():
    bars = [bar("2025-03-05", c=10.0), bar("2025-03-06", c=None), bar("2025-03-07", c=12.0)]
    assert make_labels(validate_bars(bars)) == []


def test_hash_matches_readme_reference_and_ignores_input_order():
    expected = hashlib.sha256(json.dumps(
        sorted(CLEAN, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    assert data_sha256(CLEAN) == expected
    assert data_sha256(list(reversed(CLEAN))) == expected


def test_hash_is_stable_for_duplicate_dates():
    a, b = bar("2025-03-06", c=11.0), bar("2025-03-06", c=11.5)
    assert data_sha256([a, b]) != data_sha256([b, a])  # received order kept for ties


def test_hash_none_when_not_serialisable():
    assert data_sha256([bar("2025-03-05", c=float("nan"))]) is None


def test_repaired_bar_replaces_history():
    history = validate_bars(CLEAN).valid
    repaired = validate_bars([bar("2025-03-06", c=11.2), bar("2025-03-07"), bar("2025-03-10")])
    merged = merge_snapshot(history, repaired)
    assert [b["date"] for b in merged] == ["2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10"]
    assert merged[1]["close"] == 11.2


def test_newly_malformed_bar_removes_old_value():
    history = validate_bars(CLEAN).valid
    snap = validate_bars([bar("2025-03-07", c=None), bar("2025-03-10")])
    assert "2025-03-07" not in [b["date"] for b in merge_snapshot(history, snap)]


def test_unsorted_input_is_sorted_and_labelled_correctly():
    r = validate_bars(list(reversed(CLEAN)))
    assert [b["date"] for b in r.valid] == sorted(b["date"] for b in CLEAN)
    assert [x["label"] for x in make_labels(r)] == [1, 0, 0]


def test_canonical_json_format():
    text = canonical_json([bar("2025-03-06"), bar("2025-03-05")])
    assert text.startswith('[{"close":11.0,"date":"2025-03-05"')
    assert " " not in text


def test_history_store_persists_and_applies_repair(tmp_path):
    path = tmp_path / "state" / "history.json"
    HistoryStore(path).apply(CLEAN)
    store = HistoryStore(path)  # simulated restart
    assert len(store.bars) == 4
    result = store.apply([bar("2025-03-06", c=11.2), bar("2025-03-07"), bar("2025-03-10")])
    assert result.ok and HistoryStore(path).bars[1]["close"] == 11.2


def test_load_csv_and_report(tmp_path):
    p = tmp_path / "nvda.csv"
    p.write_text("Date,Open,High,Low,Close,Volume\n"
                 "2025-03-05,10,12,9,10,1000\n"
                 "2025-03-06,10,12,9,,1000\n"
                 "2025-03-07,10,12,9,11,1000\n", encoding="utf-8")
    report = quality_report(load_csv(p))
    assert report["rows_valid"] == 2 and report["reasons"] == {"NULL_CLOSE": 1}
    assert report["labelled_rows"] == 0  # never label across the quarantined session
