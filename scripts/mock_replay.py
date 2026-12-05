"""Full offline replay of the mock market on the real CSV, in-process (no network).

Trains a model on the warm-up part only (so trained_through < first as_of), then runs every
event through the real agent, including malformed/repair, 503, 429, stale and a
volatility/volume shift that should trigger drift -> retrain -> quality gate.
Usage: python scripts/mock_replay.py data/nvda.csv evidence/mock_replay
"""

import json
import os
import shutil
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent import Agent  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.data import load_csv, validate_bars  # noqa: E402
from src.mock_server import MockMarket, create_app, parse_scenarios  # noqa: E402
from src.serving import ServingState  # noqa: E402
from src.train import train_and_register  # noqa: E402

EVENTS = 40
SCENARIOS = "3:malformed,6:e503,7:e429,9:stale,12:shift"


def main(csv: str, out: str) -> None:
    out_dir = Path(out)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.environ["MLFLOW_TRACKING_URI"] = f"file:{(out_dir / 'mlruns').resolve()}"
    bars = validate_bars(load_csv(csv)).valid
    market = MockMarket(bars, EVENTS, parse_scenarios(SCENARIOS), session_id="mock-01", token="tok")
    models = str(out_dir / "models")
    seed = train_and_register(bars[: market.warm], models, str(out_dir),
                              {"data_ref": "csv warm-up part"}, "mock replay seed")
    print("seed model:", seed["version"], "gate", seed["gate"]["passed"])
    settings = load_settings({"ROLL_NO": "22I-1357", "DATA_MODE": "replay",
                              "MARKET_API_URL": "http://mock", "MARKET_API_TOKEN": "tok",
                              "SESSION_ID": "mock-01", "EVIDENCE_PATH": str(out_dir)})
    agent = Agent(settings, ServingState(models, settings.roll_no),
                  TestClient(create_app(market), base_url="http://mock"),
                  sleep=lambda s: None, background_retrain=False)
    agent.step()
    for _ in range(EVENTS + 1):
        market.advance()
        agent.step()
    agent.outbox.flush()
    events = [json.loads(x) for x in (out_dir / "agent_events.jsonl").read_text().splitlines()]
    summary = {
        "events": EVENTS, "scenarios": SCENARIOS,
        "accepted": len(market.predictions),
        "statuses": sorted({(p["payload"]["status"], p["payload"]["reason_code"])
                            for p in market.predictions.values()}),
        "evidence_accepted": len(market.evidence),
        "lifecycle": [(e["event_id"], e["action"], e["outcome"]) for e in events
                      if e["action"] in ("DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                                         "PROMOTE", "REJECT", "ERROR", "ABSTAIN")
                      and e["outcome"] not in ("OK",)],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
