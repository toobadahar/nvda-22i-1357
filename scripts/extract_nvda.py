"""One-off: extract NVDA rows from the instructor workbook into data/nvda.csv.

Only selects and reformats; it does not fix values. Validation is src/data.py's job.
Usage: python scripts/extract_nvda.py <all_stocks.xlsx> data/nvda.csv
"""

import sys
from pathlib import Path

import pandas as pd

REQUIRED = ["date", "open", "high", "low", "close", "volume"]
SYMBOL_COLUMNS = ("name", "symbol", "ticker")


def main(src: str, dst: str) -> None:
    df = pd.read_excel(src, engine="openpyxl") if src.endswith(".xlsx") else pd.read_csv(src)
    df.columns = [str(c).strip().lower() for c in df.columns]
    symbol_col = next((c for c in SYMBOL_COLUMNS if c in df.columns), None)
    if symbol_col:
        df = df[df[symbol_col].astype(str).str.strip().str.upper() == "NVDA"]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"missing columns {missing}; found {list(df.columns)}")
    df = df[REQUIRED].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    vol = df["volume"]
    if vol.dropna().apply(lambda v: float(v).is_integer()).all():
        df["volume"] = vol.astype("Int64")
    df = df.sort_values("date", kind="stable")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"wrote {len(df)} rows to {dst}: {df['date'].iloc[0]} .. {df['date'].iloc[-1]}")
    print("empty cells per column:", df.isna().sum().to_dict())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
