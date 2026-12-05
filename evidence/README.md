# Evidence index

| Path | What it shows |
|---|---|
| `data_quality_report.json` | validation of the development CSV (0 quarantined, UP fraction 0.5405, data_sha256) |
| `model_manifest.json` | serving model: path, version, sha256, trained_through, data hash, DVC md5, git commit, MLflow run id, validation metrics, promotion record |
| `../models/registry.json` | model versions, serving/previous pointers, promotion history |
| `../mlruns/` | MLflow runs for dvc-v1 and dvc-v2 training |
| `mock_replay/` | full 40-event replay on the real CSV: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, raw `snapshots/`, `summary.json`, its own MLflow runs and registry |
| `alert_delivery/` | redacted Alertmanager log/alerts, Prometheus rules, Slack screenshot |
| runtime (volume `evidence`) | live replay `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/`, `state/` |

Collect runtime evidence after replay: `docker compose cp app:/evidence ./evidence/replay`.
