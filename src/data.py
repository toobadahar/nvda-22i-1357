"""Bar loading, validation/quarantine, canonical hashing, labels and snapshot merge.

Data-quality problems are reported here and never treated as statistical drift.
"""

import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from itertools import pairwise
from datetime import date as Date
from pathlib import Path

REQUIRED = ("date", "open", "high", "low", "close", "volume")
PRICES = ("open", "high", "low", "close")


@dataclass(frozen=True)
class Quarantined:
    bar: object
    reasons: tuple[str, ...]


@dataclass
class ValidationResult:
    valid: list[dict] = field(default_factory=list)          # normalised, sorted by date
    quarantined: list[Quarantined] = field(default_factory=list)
    bad_dates: set[str] = field(default_factory=set)         # parsable dates of quarantined bars

    @property
    def ok(self) -> bool:
        return not self.quarantined


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _parse_date(v) -> str | None:
    if not isinstance(v, str) or len(v) != 10:
        return None
    try:
        return Date.fromisoformat(v).isoformat()
    except ValueError:
        return None


def bar_problems(bar) -> list[str]:
    """Return reason codes for one bar; empty list means the bar is valid."""
    if not isinstance(bar, dict):
        return ["NOT_AN_OBJECT"]
    problems = [f"MISSING_{k.upper()}" for k in REQUIRED if k not in bar]
    if "date" in bar and _parse_date(bar["date"]) is None:
        problems.append("INVALID_DATE")
    prices_ok = True
    for k in PRICES:
        if k not in bar:
            prices_ok = False
            continue
        v = bar[k]
        if v is None:
            problems.append(f"NULL_{k.upper()}")
        elif not _is_number(v):
            problems.append(f"NON_NUMERIC_{k.upper()}")
        elif v <= 0:
            problems.append(f"NON_POSITIVE_{k.upper()}")
        else:
            continue
        prices_ok = False
    if prices_ok:
        o, h, lo, c = (bar[k] for k in PRICES)
        if not (lo <= min(o, c) and h >= max(o, c) and lo <= h):
            problems.append("OHLC_INCONSISTENT")
    if "volume" in bar:
        v = bar["volume"]
        if v is None:
            problems.append("NULL_VOLUME")
        elif not _is_number(v):
            problems.append("NON_NUMERIC_VOLUME")
        elif v < 0:
            problems.append("NEGATIVE_VOLUME")
        elif float(v) != int(v):
            problems.append("FRACTIONAL_VOLUME")
    return problems


def validate_bars(bars: list) -> ValidationResult:
    """Split received bars into valid and quarantined. Duplicate dates quarantine every copy."""
    checked = [(bar, bar_problems(bar)) for bar in bars]
    counts: dict[str, int] = {}
    for bar, _ in checked:
        d = _parse_date(bar.get("date")) if isinstance(bar, dict) else None
        if d:
            counts[d] = counts.get(d, 0) + 1
    result = ValidationResult()
    for bar, problems in checked:
        d = _parse_date(bar.get("date")) if isinstance(bar, dict) else None
        if d and counts[d] > 1:
            problems = problems + ["DUPLICATE_DATE"]
        if problems:
            result.quarantined.append(Quarantined(bar, tuple(problems)))
            if d:
                result.bad_dates.add(d)
        else:
            result.valid.append({
                "date": d,
                **{k: float(bar[k]) for k in PRICES},
                "volume": int(bar["volume"]),
            })
    result.valid.sort(key=lambda b: b["date"])
    return result


def canonical_json(bars: list) -> str:
    """README canonical form: bars sorted by date (stable for duplicates), sorted keys,
    compact separators, UTF-8, no NaN. Raises TypeError/ValueError if not serialisable."""
    ordered = sorted(bars, key=lambda b: str(b.get("date", "")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def data_sha256(bars: list) -> str | None:
    """README reference hash over the RECEIVED bars; None if they cannot be serialised."""
    try:
        text = canonical_json(bars)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_labels(result: ValidationResult) -> list[dict]:
    """label = 1 iff next session close > this close (ties = 0).

    A row is labelled only when both it and the immediately following received
    session are valid; we never skip over a quarantined session.
    """
    valid = {b["date"]: b for b in result.valid}
    dates = sorted(set(valid) | result.bad_dates)
    rows = []
    for d, nxt in pairwise(dates):
        if d in valid and nxt in valid:
            rows.append({"date": d, "next_date": nxt,
                         "label": int(valid[nxt]["close"] > valid[d]["close"])})
    return rows


def merge_snapshot(history: list[dict], result: ValidationResult) -> list[dict]:
    """Latest snapshot is authoritative for every date in its covered range.

    History outside that range is kept; inside it, only the snapshot's valid bars remain
    (a repaired bar replaces the old one; a newly malformed bar removes it).
    """
    covered = [b["date"] for b in result.valid] + list(result.bad_dates)
    if not covered:
        return sorted(history, key=lambda b: b["date"])
    first, last = min(covered), max(covered)
    kept = [b for b in history if not first <= b["date"] <= last]
    return sorted(kept + result.valid, key=lambda b: b["date"])


class HistoryStore:
    """Canonical valid-bar history persisted as JSON, updated with merge_snapshot.

    Writes are atomic (temp file + rename) so a crash never leaves a half-written store.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.bars: list[dict] = (json.loads(self.path.read_text(encoding="utf-8"))
                                 if self.path.exists() else [])

    def apply(self, received: list) -> ValidationResult:
        result = validate_bars(received)
        self.bars = merge_snapshot(self.bars, result)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.bars), encoding="utf-8")
        tmp.replace(self.path)
        return result


def _cell(text: str):
    text = text.strip()
    if text == "":
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def load_csv(path: str | Path) -> list[dict]:
    """Read the CSV as raw bars (empty cells -> None). Validation happens separately."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [h.strip().lower() for h in reader.fieldnames or []]
        missing = [k for k in REQUIRED if k not in header]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        reader.fieldnames = header
        return [{"date": row["date"].strip(), **{k: _cell(row[k] or "") for k in REQUIRED[1:]}}
                for row in reader]


def quality_report(bars: list) -> dict:
    result = validate_bars(bars)
    reasons: dict[str, int] = {}
    for q in result.quarantined:
        for r in q.reasons:
            reasons[r] = reasons.get(r, 0) + 1
    labels = make_labels(result)
    return {
        "rows_received": len(bars),
        "rows_valid": len(result.valid),
        "rows_quarantined": len(result.quarantined),
        "reasons": reasons,
        "quarantined_dates": sorted(result.bad_dates),
        "first_date": result.valid[0]["date"] if result.valid else None,
        "last_date": result.valid[-1]["date"] if result.valid else None,
        "labelled_rows": len(labels),
        "up_fraction": round(sum(r["label"] for r in labels) / len(labels), 4) if labels else None,
        "data_sha256": data_sha256(bars),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m src.data <input.csv> <report.json>")
    report = quality_report(load_csv(sys.argv[1]))
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
