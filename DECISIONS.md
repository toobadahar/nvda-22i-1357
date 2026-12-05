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

## D14 — Agent design (explicit tool policy)
Phase state machine: WAITING (one warm-up fetch) -> OPEN (fetch, verify session_id/event_id/as_of,
validate, drift check, predict, persist envelope, submit) -> CLOSED (one identical retry to recover a
possibly lost receipt) -> FINISHED (settle matured labels). One decision per event: decisions.json is
written atomically BEFORE the POST; after a restart a PENDING envelope is re-sent unchanged.
Retries: transport/429/503 within the deadline, honouring Retry-After; 401/403/409/422/413 are final.
Evidence goes to a persisted outbox flushed by a separate thread, so uploads never delay predictions.

## D15 — Abstention rules
Abstain only when unsafe: INVALID_DATA if the as_of bar is invalid or the snapshot cannot be hashed;
MODEL_UNAVAILABLE if no model loads or trained_through > as_of. Earlier quarantined bars do not block a
prediction; missing features fall back to the baseline probability. Abstentions score Brier 1.

## D16 — Drift statistic and thresholds
Data drift: two-sample KS on abs log return, log volume and intraday range, last 20 sessions vs the
250 before; alert if min p-value < 0.001 (strict because 3 tests run every event; 20 samples is about
one trading month). Performance drift: last 20 matured PREDICTED records, min 15, alert if model Brier >
1.10 x baseline Brier. Only a NEW alert (no-drift -> drift) triggers retraining; data-quality failures
skip the drift check (SKIPPED_INVALID_DATA). Mock replay on the real CSV detected a x3 return / x4
volume shift 8 sessions after it started.

## D17 — Retraining and gate in replay
A new alert queues a background retrain on the validated history (polling continues). Insufficient
labelled rows -> TRAIN BLOCKED, pending flag stays set, retried automatically on later events. Gate adds a
holdout check: on the last 60 labelled rows the candidate (refit before the holdout) must not be worse
than the incumbent + 0.002 Brier. The incumbent may have trained on those rows, so the test is
conservative. Pass -> atomic promote + reload; fail -> REJECT, incumbent keeps serving.

## D18 — Deployment and monitoring
compose.yaml: app (port 8000), prometheus (9090), alertmanager (9093), grafana (3000), named volumes
for evidence, models, mlruns, prometheus, alertmanager, grafana; ./data mounted read-only. Same
`docker compose up --build -d` for offline and replay; only .env changes. On first start the image's
committed models are copied into the empty models volume. Prometheus/Alertmanager bind to 127.0.0.1
(reach them on a cloud VM through an SSH tunnel); only the API and password-protected Grafana are public.
Slack: the webhook lives only in .env and reaches Alertmanager as a Docker secret file
(slack_api_url via api_url_file), so it is never in Git, configs, logs or dashboards.
Alert rules: drift detected, data validation failures in 15 min, >2 submission failures in 15 min,
service down 1 min. Optional profiles: `mock` (local mock market that continues after the CSV with
synthetic sessions) and `mlflow` (MLflow UI).

## D19 — Verified outcomes
Mock replay on the real CSV (40 events): 39 accepted (stale event correctly not submitted),
malformed bar -> INVALID_DATA abstention with drift check skipped, 503/429 retried with identical
payloads, shift -> drift detected at evt-0024 -> retrain -> gate PASS -> promoted (evidence/mock_replay).
Forced rejection, blocked retrain with automatic resume, crash-restart idempotency and fallback after a
corrupted model are covered by tests (tests/test_agent.py, tests/test_model.py).

## Debugging log (AI mistakes caught)
1. DVC: `git add data/.gitignore` failed because the root .gitignore already ignores data/*.csv, so the
   commit and tag silently did not happen. Caught in a sandbox run; command removed.
2. MLflow 3.18 rejects the file store by default; opted in explicitly (D12).
3. Lightweight git tags are not pushed by --follow-tags; pushed explicitly.
4. Registry stored model paths relative to the training folder, so a registry copied into the container
   would not load (/ready 503). Now resolved inside the registry folder; regression test added.
5. Compose mock replayed CSV dates earlier than the seed model's trained_through, which would force
   MODEL_UNAVAILABLE abstentions; the mock now continues after the CSV with synthetic sessions.
6. WSL could not see Docker until Docker Desktop's WSL integration was enabled for Ubuntu.

## D20 — Operator console (Connect window)
`GET /` shows live status (latest prediction, agent state, model, drift, receipt) and a "Connect"
window to point the agent at a market API URL/session/token. The agent still starts automatically
from .env, so no click is required for replay. The URL is probed with GET /v1/session (token and
session must match) before switching, and the token is never returned, logged or stored on disk
(an override lasts until restart; .env is the durable configuration). By choice the window needs no
password; CONSOLE_PASSWORD can be set in .env to require one (5 wrong attempts -> 60 s lockout).
Accepted risk: anyone with the link can repoint the agent to another working API; on plain HTTP the
token travels unencrypted. Agent state is namespaced per session so event ids never collide.
