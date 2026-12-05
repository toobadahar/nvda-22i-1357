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

## D10 — Features and model
Six backward-looking features (1/2/5-day log returns, 10-day return volatility, intraday
range, 20-day log-volume z-score). Candidates: L2 logistic regression (C=0.1) and a small
HistGradientBoosting; the lower walk-forward Brier wins. Probabilities are shrunk toward
the causal baseline: p = b + lambda*(p_model - b), lambda chosen from a frozen grid
(0..1) by walk-forward Brier; lambda=0 means "serve the baseline" when the model has no skill.
If a feature row is incomplete, the baseline probability is served (no abstention).

## D11 — Walk-forward evaluation
Expanding window, first fit after 250 labelled rows, refit every 20 sessions. A model that
predicts rows from date d is trained only on rows whose label matured by d (next_date <= d).
The baseline is recomputed causally per row (last 60 matured labels, clipped 0.05..0.95),
exactly like the instructor's scoring rule. Reported: Brier, log loss, accuracy, balanced
accuracy, baseline Brier, skill. Lambda selection uses the same rows (mild optimism; noted).

## D12 — MLflow file store, models committed
MLflow 3.18 refuses the file store unless MLFLOW_ALLOW_FILE_STORE=true; we opt in because
sqlite needs extra heavy packages on a slow link. mlruns/ and models/ are small and are
committed so the instructor can inspect runs and reload the served model.

## D13 — Quality gate (fixed in src/policy.py)
Promote only if: >= 100 walk-forward predictions, candidate Brier <= baseline Brier on the
same rows, and (when an incumbent exists) candidate Brier <= incumbent Brier + 0.002.
Failing candidates are registered but never served. Registry keeps the previous model;
a corrupted/missing serving artifact (sha256 mismatch) falls back to it automatically.
