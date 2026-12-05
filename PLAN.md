# PLAN — NVDA Market Intelligence (nvda-22i-1357)

## Goal
A self-operating Docker Compose service: offline mode trains/evaluates on the local CSV;
replay mode polls the instructor API, submits one idempotent prediction per OPEN event,
sends evidence, detects drift, auto-retrains behind a fixed quality gate, keeps serving
through failures. Deployed on a cloud VM reachable by the instructor for one week.

## Priority rule
Effort follows marks. 15-mark areas first (ML, DevOps, Agent, Monitoring), cheap
marks taken early (CI, DVC), polish last.

## Stages (time budget, 180 min)
| # | Stage | Rubric area (marks) | Min |
|---|---|---|---|
| 1 | Scaffold, config validation, frozen policy module, prompt logger | Planning (10) | 10 |
| 2 | Data: CSV load, validation + quarantine, labels, canonical data_sha256 | Data (10), ML leakage | 20 |
| 3 | Features, logistic regression, walk-forward eval vs base rate, MLflow run, model manifest | ML (15), Lifecycle (10) | 25 |
| 4 | FastAPI endpoints + Prometheus metrics, Dockerfile, compose | DevOps (15), Monitoring | 20 |
| 5 | GitHub Actions: tests, image build, GHCR publish | DevOps | 10 |
| 6 | DVC: initial + changed snapshot, hashes | Data | 10 |
| 7 | Mock market server + replay agent: polling, identity checks, persisted envelope, retries, receipts, evidence outbox | Agent (15) | 35 |
| 8 | Drift (PSI + rolling Brier), auto-retrain, quality gate, promote/reject, fallback | Monitoring (15) | 25 |
| 9 | Prometheus, Grafana panel, Alertmanager -> Slack | Monitoring | 15 |
| 10 | Cloud VM deploy, submission.json, README/DECISIONS final, challenge.md | All | 10 |

## Top risks
1. Exactly-once submission across restarts -> persist envelope before POST, key by event_id.
2. Data correctness -> byte-exact canonical hash, snapshot authoritative, malformed != drift.
3. Leakage / overconfidence -> trained_through includes label date; probabilities shrunk to base rate.
4. Cloud VM may not reach instructor API if it is campus-only -> confirm before replay.

## Plan evolution
- Stage 1 done: scaffold, 9 tests passing.
- Stages re-ordered to the detailed S2-S10 prompt list (data+DVC, ML, MLflow, API, agent, drift, Docker/monitoring, CI last).
- Stage 2 code done: validation, quarantine, labels, canonical hash, history store; 32 tests.
- Stage 3+4 done: logreg (shrink 0.5) walk-forward Brier 0.2493 vs baseline 0.2515 (skill 0.9%), 998 preds; MLflow runs v1 (dvc-v1) + v2 (dvc-v2), both promoted; reload verified.
- S6-S8 done: agent + drift + retrain (mock replay on real CSV: drift -> retrain -> promote), compose stack with Prometheus/Alertmanager/Grafana; close-out docs and submission.json.
