# NVDA Market Intelligence

Daily probability that NVDA closes higher next session, served as a self-operating
Docker Compose service. Research simulation only: not investment advice, no trading.

## Quick start (development)
    python3 -m venv .venv && source .venv/bin/activate
    make install      # pinned dependencies + pytest
    make test         # run test suite
    cp .env.example .env   # then edit; never commit .env

## Modes
- `DATA_MODE=offline` (default): uses `DATASET_PATH` CSV only, never contacts the instructor API.
- `DATA_MODE=replay`: polls `MARKET_API_URL`; requires `MARKET_API_TOKEN` and `SESSION_ID`.

## Layout
    src/        application code (config, policy, ...)
    tests/      pytest suite
    scripts/    helper scripts (prompt logger)
    monitoring/ Prometheus, Grafana, Alertmanager configs
    evidence/   exported evidence (raw runtime data is git-ignored)

## Limitations
Next-day direction is close to random; the model aims for calibrated probabilities that
beat a base-rate baseline in Brier score, not high accuracy. No guarantee of returns.
