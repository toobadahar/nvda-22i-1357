# DECISIONS

## D1 — Default mode is offline
Missing DATA_MODE never contacts the instructor API. Offline needs only ROLL_NO;
replay fails at startup listing every missing credential (values never printed).

## D2 — Decision thresholds live in src/policy.py, not env
README forbids runtime overrides of frozen criteria. A test asserts policy.py never
reads environment variables.

## D3 — Secrets excluded from repr/logs
Token and Slack webhook use repr=False; prompt logger redacts Bearer tokens and webhook URLs.

## D4 — mlflow-skinny client, DVC outside runtime image
Full mlflow is heavy for slow internet/8 GB RAM. The app logs runs with the skinny client;
UI runs as a separate container. DVC is a dev-only extra (`.[ops]`).

## D5 — Model family (planned)
Few features + regularised logistic regression, probabilities shrunk toward base rate,
because scoring is Brier vs base-rate baseline and next-day direction is near-random.

## D6 — Data quality is checked before drift, never confused with it
Every snapshot is validated first (README field rules); invalid bars are quarantined
and the raw snapshot archived. Features, training and drift statistics use only valid
bars. If a snapshot is invalid, DRIFT_CHECK records SKIPPED_INVALID_DATA and no retrain
is triggered. Training has its own data gate (minimum valid rows, no duplicates, labels
never beyond as_of). A test feeds malformed bars and asserts no drift alert.

## D7 — Labels never skip a quarantined session
A row is labelled only if it and the immediately following received session are both
valid; using the session after a bad one would create the wrong target.

## D8 — Duplicate dates quarantine every copy
We do not guess which duplicate is correct; the date is excluded until a later snapshot
repairs it. History store writes are atomic (temp file + rename).

## D9 — Development dataset
Instructor workbook all_stocks_5yr.xlsx filtered to NVDA by scripts/extract_nvda.py
(selection only, no value changes): 1259 rows 2013-02-08..2018-02-07, 0 quarantined,
UP fraction 0.5405 (report: evidence/data_quality_report.json).
