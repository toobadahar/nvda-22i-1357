import json
import threading

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.agent import Agent
from src.config import load_settings
from src.data import data_sha256
from src.features import build_dataset
from src.mock_server import MockMarket, create_app
from src.model import fit
from src.registry import Registry
from src.serving import ServingState
from tests.test_model import synthetic_bars

WARM = 420


def metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels or None) or 0.0


class Harness:
    def __init__(self, tmp_path, events=6, scenarios=None, trainer=None, with_model=True,
                 background=False, token="tok"):
        self.bars = synthetic_bars(WARM + events + 1, seed=7)
        self.market = MockMarket(self.bars, events, scenarios or {}, session_id="s1", token="tok")
        self.http = TestClient(create_app(self.market), base_url="http://mock")
        self.models = tmp_path / "models"
        if with_model:
            ds, _, valid = build_dataset(self.bars[:WARM])
            reg = Registry(self.models)
            m = reg.register(reg.next_version(), {"kind": "logreg", "shrink": 0.5,
                                                  "estimator": fit(ds, "logreg")},
                             {"trained_through": valid[-1]["date"], "validation_metrics": {}})
            reg.promote(m["model_version"], "seed")
        self.settings = load_settings({
            "ROLL_NO": "22I-1357", "DATA_MODE": "replay", "MARKET_API_URL": "http://mock",
            "MARKET_API_TOKEN": token, "SESSION_ID": "s1", "EVIDENCE_PATH": str(tmp_path / "ev"),
            "POLL_SECONDS": "1"})
        self.trainer, self.background = trainer, background
        self.agent = self.new_agent()

    def new_agent(self):
        state = ServingState(str(self.models), "22I-1357")
        return Agent(self.settings, state, self.http, trainer=self.trainer, sleep=lambda s: None,
                     background_retrain=self.background)

    def event(self):
        self.market.advance()
        self.agent.step()

    def lines(self, name):
        p = self.agent.ev / name
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def actions(self, action=None):
        return [(e["action"], e["outcome"]) for e in self.lines("agent_events.jsonl")
                if action is None or e["action"] == action]


def test_full_clean_replay(tmp_path):
    h = Harness(tmp_path, events=5)
    h.agent.step()                                   # WAITING: warm-up
    for _ in range(5):
        h.event()
    h.market.advance()                               # FINISHED
    h.agent.step()
    assert len(h.market.predictions) == 5
    preds = h.lines("predictions.jsonl")
    assert [p["http_status"] for p in preds] == [201] * 5
    for p in preds:
        env = p["payload"]
        assert env["status"] == "PREDICTED" and 0 <= env["probability_up"] <= 1
        assert env["direction"] == ("UP" if env["probability_up"] > 0.5 else "DOWN")
        assert env["trained_through"] <= env["as_of"] and env["drift_detected"] is False
    first_view = h.bars[:WARM + 1]
    assert preds[0]["payload"]["data_sha256"] == data_sha256(first_view)
    assert len(h.actions("DRIFT_CHECK")) == 5
    assert h.agent.outbox.flush() == 0
    assert len(h.market.evidence) == len(h.lines("agent_receipts.jsonl")) > 0
    assert all(r["http_status"] == 201 for r in h.lines("agent_receipts.jsonl"))


def test_no_new_decision_for_accepted_event(tmp_path):
    h = Harness(tmp_path, events=2)
    h.event()
    h.agent.step()
    h.new_agent().step()                             # restart, same event still OPEN
    assert len(h.market.posts) == 1


def test_crash_after_persist_resubmits_identical_payload(tmp_path):
    h = Harness(tmp_path, events=2)
    h.market.advance()

    def crash(*a, **k):
        raise RuntimeError("simulated crash before POST")
    h.agent.submit = crash
    with pytest.raises(RuntimeError):
        h.agent.step()
    stored = json.loads((h.agent.ev / "state" / "decisions.json").read_text())["evt-0001"]
    assert stored["status"] == "PENDING" and not h.market.posts
    h.new_agent().step()                             # restart
    assert h.market.posts == [stored["envelope"]]
    assert h.market.predictions["evt-0001"]["payload"] == stored["envelope"]


@pytest.mark.parametrize("code", [429, 503])
def test_transient_errors_retry_identical_payload(tmp_path, code):
    h = Harness(tmp_path, events=1, scenarios={1: f"e{code}"})
    before = metric("nvda_submission_failures_total")
    h.event()
    statuses = [p["http_status"] for p in h.lines("predictions.jsonl")]
    assert statuses == [code, 201]
    assert h.market.posts[0] == h.market.posts[1]
    assert metric("nvda_submission_failures_total") == before + 1


@pytest.mark.parametrize("code, kind", [(409, "CLOSED_OR_CONFLICT"), (422, "CONTRACT_ERROR")])
def test_final_errors_are_not_retried(tmp_path, code, kind):
    h = Harness(tmp_path, events=1)
    h.market.fail_next = [code]
    h.event()
    h.agent.step()
    assert len(h.market.posts) == 1
    assert ("ERROR", kind) in h.actions("ERROR")


def test_bad_token_is_a_config_error_and_agent_keeps_running(tmp_path):
    h = Harness(tmp_path, events=1, token="wrong")
    h.market.advance()
    h.agent.step()
    assert ("ERROR", "SESSION_HTTP_401") in h.actions("ERROR") and not h.market.posts


def test_stale_event_gets_no_submission(tmp_path):
    h = Harness(tmp_path, events=2, scenarios={1: "stale"})
    h.event()
    assert not h.market.posts
    h.event()
    assert list(h.market.predictions) == ["evt-0002"]


def test_malformed_bar_abstains_then_repaired_bar_predicts(tmp_path):
    h = Harness(tmp_path, events=2, scenarios={1: "malformed"})
    before = metric("nvda_data_validation_failures_total")
    h.event()
    env = h.market.predictions["evt-0001"]["payload"]
    assert env["status"] == "ABSTAINED" and env["reason_code"] == "INVALID_DATA"
    assert env["probability_up"] is None and env["direction"] is None
    assert env["drift_detected"] is False and env["data_sha256"] is not None
    assert metric("nvda_data_validation_failures_total") == before + 1
    assert ("DRIFT_CHECK", "SKIPPED_INVALID_DATA") in h.actions("DRIFT_CHECK")
    h.event()                                        # snapshot repairs the earlier bar
    assert h.market.predictions["evt-0002"]["payload"]["status"] == "PREDICTED"
    repaired = {b["date"]: b for b in h.agent.history.bars}[env["as_of"]]
    assert repaired["close"] == h.bars[WARM]["close"]


def test_identity_mismatch_is_discarded(tmp_path):
    h = Harness(tmp_path, events=1)
    h.market.advance()
    real = h.agent.client.bars
    h.agent.client.bars = lambda limit: (200, {**real(limit)[1], "event_id": "evt-9999"}, {})
    h.agent.step()
    assert not h.market.posts
    assert ("FETCH", "IDENTITY_MISMATCH_DISCARDED") in h.actions("FETCH")


def test_no_model_abstains_model_unavailable(tmp_path):
    h = Harness(tmp_path, events=1, with_model=False)
    h.event()
    assert h.market.predictions["evt-0001"]["payload"]["reason_code"] == "MODEL_UNAVAILABLE"


def fake_trainer(models, promote: bool, calls: list):
    def train(bars, reason):
        calls.append(reason)
        reg = Registry(models)
        model, _ = reg.load_serving()
        m = reg.register(reg.next_version(), model, {"trained_through": bars[-1]["date"],
                                                      "validation_metrics": {}})
        gate = {"passed": promote, "checks": {"beats_baseline": promote}}
        out = {"blocked": False, "version": m["model_version"], "gate": gate, "promoted": promote,
               "candidate": m}
        if promote:
            reg.promote(m["model_version"], reason)
        return out
    return train


@pytest.mark.parametrize("promote", [True, False])
def test_volatility_shift_drift_triggers_retrain_then_promote_or_reject(tmp_path, promote):
    calls = []
    h = Harness(tmp_path, events=25, scenarios={1: "shift"})
    h.agent.trainer = fake_trainer(h.models, promote, calls)
    before = metric("nvda_model_retrains_total", outcome="promoted" if promote else "rejected")
    for _ in range(25):
        h.event()
        if calls:
            break
    assert ("DRIFT_CHECK", "DETECTED") in h.actions("DRIFT_CHECK")
    assert len(calls) == 1                           # one new actionable alert -> one retrain
    names = [a for a, _ in h.actions()]
    assert names.index("RETRAIN_REQUESTED") < names.index("TRAIN") < names.index("QUALITY_CHECK")
    serving = Registry(h.models).index["serving"]
    if promote:
        assert ("PROMOTE", "SERVING") in h.actions() and serving == "nvda-v2"
        assert h.agent.state.status.model_version == "nvda-v2"
    else:
        assert ("REJECT", "INCUMBENT_KEPT") in h.actions() and serving == "nvda-v1"
    assert metric("nvda_model_retrains_total", outcome="promoted" if promote else "rejected") == before + 1
    assert metric("nvda_drift_detected") == 1


def test_blocked_retrain_resumes_automatically(tmp_path):
    h = Harness(tmp_path, events=3)
    calls = []
    ok = fake_trainer(h.models, True, calls)

    def trainer(bars, reason):
        if not calls:
            calls.append("blocked")
            return {"blocked": True, "report": {"blocked": "insufficient labelled rows"}}
        return ok(bars, reason)
    h.agent.trainer = trainer
    h.agent.meta.data["pending_retrain"] = True
    h.event()
    assert ("TRAIN", "BLOCKED_INSUFFICIENT_DATA") in h.actions("TRAIN")
    h.event()                                        # resumes without any command
    assert ("PROMOTE", "SERVING") in h.actions("PROMOTE")


def test_polling_continues_while_training(tmp_path):
    release = threading.Event()

    def slow_trainer(bars, reason):
        release.wait(10)
        return {"blocked": True, "report": {}}
    h = Harness(tmp_path, events=3, trainer=slow_trainer, background=True)
    h.agent.meta.data["pending_retrain"] = True
    h.event()
    assert h.agent.retrain_thread.is_alive()
    h.event()                                        # next event served during training
    assert set(h.market.predictions) == {"evt-0001", "evt-0002"}
    release.set()
    h.agent.retrain_thread.join(5)


def test_mock_extension_continues_after_history():
    from src.data import validate_bars
    from src.mock_server import extend
    bars = synthetic_bars(300)
    ext = extend(bars, 10)
    assert len(ext) == 310 and ext[300]["date"] > bars[-1]["date"]
    assert validate_bars(ext).ok
