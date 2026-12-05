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
