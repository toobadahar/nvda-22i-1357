# NVDA Market Intelligence (nvda-22i-1357)

A self-operating service that estimates P(NVDA closes higher next session) and, in replay
mode, polls the instructor API, submits one idempotent prediction per OPEN event, uploads
evidence, detects drift, retrains automatically behind a fixed quality gate and keeps serving.
**Research simulation only: not investment advice, no trading, no guarantee of returns.**

## Quick start

```bash
cp .env.example .env            # fill ROLL_NO, mode, credentials, SLACK_WEBHOOK_URL, GRAFANA_ADMIN_PASSWORD
docker compose up --build -d    # same command for offline and replay
docker compose ps               # app should become healthy
curl localhost:8000/health
```

| Mode | .env | Behaviour |
|---|---|---|
| offline (default) | `DATA_MODE=offline` | Uses only `DATASET_PATH`; never contacts the instructor API. Serves the committed model (trains one if none). |
| replay | `DATA_MODE=replay`, `MARKET_API_URL` (no `/v1`), `MARKET_API_TOKEN`, `SESSION_ID` | Agent starts automatically and polls `/v1/session`. Missing credentials -> clear startup error (exit 2). |

## Test and train

| What | Local (venv) | Inside the deployment |
|---|---|---|
| Tests | `make test` | `make docker-test` (`docker compose exec app python -m pytest`) |
| Train | `make train` | `make docker-train` (`docker compose exec app python -m src.train`) |
| Lint | `ruff check src tests scripts` | CI |

Development setup: `python3.12 -m venv .venv && source .venv/bin/activate && make install`.

## Data and versions (DVC)
`data/nvda.csv` (1259 NVDA rows, 2013-02-08..2018-02-07) is tracked by DVC with an in-repo
packaged remote (`dvcstore/`), so a clone can restore it with `dvc pull`.

```bash
git checkout dvc-v1 -- data/nvda.csv.dvc && dvc checkout   # v1: CSV without last 60 rows (1200 lines)
git checkout dvc-v2 -- data/nvda.csv.dvc && dvc checkout   # v2: full CSV (1260 lines)
```

## Architecture

```
instructor API --GET session/bars--> Agent (src/agent.py) --POST predictions--> instructor API
                                      |  fetch -> validate -> drift_check -> predict -> submit
                                      |  outbox thread --POST agent-events--> instructor API
                                      |  retrain thread -> train_and_register -> quality gate -> promote/reject
FastAPI (src/api.py) :8000  <- ServingState (model + status)  -> Prometheus -> Alertmanager -> Slack
                                                                           -> Grafana dashboard
```

| Module | Role |
|---|---|
| `src/config.py` | env validation (connection settings only) |
| `src/policy.py` | **frozen** thresholds: drift, gate, training (never read from env) |
| `src/data.py` | validation + quarantine, labels, canonical JSON / `data_sha256`, history store |
| `src/features.py`, `src/model.py` | leakage-safe features, logistic regression vs HGB, shrinkage, walk-forward, gate |
| `src/registry.py` | versioned models, serving pointer, atomic promote/rollback, fallback |
| `src/train.py` | training + MLflow run + manifest + gate (CLI and agent) |
| `src/drift.py` | KS data drift + rolling-Brier performance drift |
| `src/agent.py` | phase state machine, idempotent submission, outbox, retraining |
| `src/mock_server.py` | development mock of the instructor contract with scenarios |

### Agent states and actions (`/agent/status`)
States: `STARTING`, `IDLE`, `WAITING`, `OPEN`, `CLOSED`, `FINISHED`, `RETRAINING`.
`last_action` uses the README enum: `FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`,
`QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`.

### Endpoints (port 8000)
`/health`, `/ready` (503 without a model), `/prediction/latest` (404 before the first attempt),
`/metrics` (all required `nvda_*` names plus extras), `/agent/status`.

## Results (walk-forward, past-only)
| Data | Model | Brier | Baseline Brier | Skill | Predictions |
|---|---|---|---|---|---|
| dvc-v1 | logreg, shrink 0.5 | 0.2498 | 0.2516 | 0.7% | 938 |
| dvc-v2 | logreg, shrink 0.5 | 0.2493 | 0.2515 | 0.9% | 998 |

Baseline = instructor rule (UP fraction of last 60 matured labels, clipped 0.05..0.95). Accuracy is
about 52% and balanced accuracy about 0.48: the edge is calibration, not direction.

## Mock replay (evidence/mock_replay/)
`python scripts/mock_replay.py data/nvda.csv evidence/mock_replay` runs 40 events on the real CSV:
malformed bar -> `ABSTAINED INVALID_DATA` (drift check skipped), 503/429 retried with the same payload,
stale event -> no submission, x3 return / x4 volume shift -> drift detected -> retrain -> gate PASS ->
promoted. Live compose demo: set replay values for `http://mock:9000` (token `mock-token`, session
`mock-01`) and run `docker compose --profile mock up --build -d`.

## Monitoring
Grafana `http://localhost:3000` (admin / `GRAFANA_ADMIN_PASSWORD`), dashboard "NVDA Market Intelligence -
Operations". Prometheus `127.0.0.1:9090`, Alertmanager `127.0.0.1:9093` (SSH tunnel on a VM).
Alerts: drift, validation failures, submission failures, service down -> Slack.
`bash scripts/force_alert.sh` sends a real alert and saves redacted evidence in `evidence/alert_delivery/`.

## Limitations
- Next-day direction is close to random; skill over the base rate is small and may vanish in replay.
- Drift detection needs 270 valid sessions of history and reacts with a delay of several sessions.
- Retraining uses only the replay history visible so far; a shift may leave too little post-shift data.
- MLflow uses the file store (opt-in, see D12); the UI needs `--profile mlflow`.
- No guarantee of returns. Not for trading.

See `PLAN.md`, `DECISIONS.md`, `prompts.jsonl`, `submission.json`.
