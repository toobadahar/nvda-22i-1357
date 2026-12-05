"""Replay agent: an explicit tool-based policy over the instructor API.

Tools: fetch, validate, drift_check, predict, submit, retrain. Every decision is traced to
agent_events.jsonl; central evidence goes through a persisted outbox (never blocks predictions).
"""

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src import metrics, policy
from src.api import latest_prediction_path
from src.config import Settings
from src.data import HistoryStore, data_sha256, make_labels, validate_bars
from src.drift import data_drift, performance_drift
from src.features import baseline_at, feature_frame
from src.model import predict_proba
from src.serving import ServingState

CENTRAL_ACTIONS = {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT",
                   "ABSTAIN", "ERROR", "SUBMIT"}
FINAL_CODES = {401, 403, 409, 413, 422}
MAX_EVIDENCE_BYTES = 60_000


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


class JsonStore:
    """Small JSON document persisted atomically (temp file + rename)."""

    def __init__(self, path: Path, default):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class MarketClient:
    def __init__(self, http: httpx.Client, token: str):
        self.http = http
        self.headers = {"Authorization": f"Bearer {token}"}

    def _call(self, method, path, **kw):
        r = self.http.request(method, path, headers=self.headers, **kw)
        try:
            body = r.json()
        except ValueError:
            body = None
        return r.status_code, body, r.headers

    def session(self):
        return self._call("GET", "/v1/session")

    def bars(self, limit: int):
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload: dict):
        return self._call("POST", "/v1/predictions", json=payload)

    def post_evidence(self, payload: dict):
        return self._call("POST", "/v1/agent-events", json=payload)


class Outbox:
    """Persisted queue of central evidence envelopes, flushed by a background thread."""

    def __init__(self, evidence: Path, client: MarketClient | None, state_dir: Path):
        self.store = JsonStore(state_dir / "outbox.json", [])
        self.receipts = evidence / "agent_receipts.jsonl"
        self.client = client
        self.lock = threading.Lock()
        metrics.OUTBOX_DEPTH.set(len(self.store.data))

    def enqueue(self, payload: dict) -> None:
        with self.lock:
            self.store.data.append(payload)
            self.store.save()
            metrics.OUTBOX_DEPTH.set(len(self.store.data))

    def flush(self) -> int:
        """Try to send everything once. Returns the number left for later."""
        with self.lock:
            pending = list(self.store.data)
        for payload in pending:
            try:
                status, body, _ = self.client.post_evidence(payload)
                error = None if status in (200, 201) else json.dumps(body)
            except httpx.HTTPError as exc:
                status, body, error = None, None, f"transport: {type(exc).__name__}"
            append_jsonl(self.receipts, {"timestamp_utc": iso(utcnow()), "payload": payload,
                                         "http_status": status,
                                         "receipt": body if status in (200, 201) else None,
                                         "error": error})
            if status in (200, 201) or status in FINAL_CODES:
                with self.lock:
                    self.store.data = [p for p in self.store.data
                                       if p["evidence_id"] != payload["evidence_id"]]
                    self.store.save()
        with self.lock:
            metrics.OUTBOX_DEPTH.set(len(self.store.data))
            return len(self.store.data)


def default_trainer(models_path: str, evidence_path: str):
    def train(bars: list, reason: str) -> dict:
        from src.train import train_and_register
        return train_and_register(bars, models_path, evidence_path,
                                  {"data_ref": "replay history snapshot"}, reason)
    return train


class Agent:
    def __init__(self, settings: Settings, state: ServingState, http: httpx.Client,
                 trainer=None, sleep=time.sleep, background_retrain=True):
        self.s = settings
        self.state = state
        self.ev = Path(settings.evidence_path)
        self.client = MarketClient(http, settings.market_api_token)
        # per-session state: event ids from different sessions never collide
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in settings.session_id) or "default"
        self.state_dir = self.ev / "state" / safe
        self.outbox = Outbox(self.ev, self.client, self.state_dir)
        self.decisions = JsonStore(self.state_dir / "decisions.json", {})
        self.meta = JsonStore(self.state_dir / "agent.json",
                              {"drift_active": False, "pending_retrain": False, "evidence_seq": 0,
                               "warmed": False})
        self.perf = JsonStore(self.state_dir / "perf.json", {})
        self.history = HistoryStore(self.state_dir / "history.json")
        self.trainer = trainer or default_trainer(state.models_path, settings.evidence_path)
        self.sleep = sleep
        self.background_retrain = background_retrain
        self.retrain_thread: threading.Thread | None = None
        self.log_lock = threading.Lock()
        self.session_id = settings.session_id
        state.update(drift_detected=self.meta.data["drift_active"])

    # --- trace ---------------------------------------------------------------------
    def log(self, action: str, outcome: str, details: dict, event_id: str | None,
            central: bool | None = None) -> str:
        with self.log_lock:
            self.meta.data["evidence_seq"] += 1
            self.meta.save()
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{self.meta.data['evidence_seq']:05d}"
            model_version = self.state.status.model_version
            now = iso(utcnow())
            append_jsonl(self.ev / "agent_events.jsonl", {
                "timestamp_utc": now, "roll_no": self.s.roll_no, "session_id": self.session_id,
                "event_id": event_id, "action": action, "outcome": outcome,
                "model_version": model_version, "details": details, "evidence_id": evidence_id})
            self.state.update(last_action=action)
            if central if central is not None else action in CENTRAL_ACTIONS:
                payload = {"schema_version": "1.0", "roll_no": self.s.roll_no,
                           "session_id": self.session_id, "event_id": event_id,
                           "evidence_id": evidence_id, "timestamp_utc": now, "action": action,
                           "outcome": outcome, "model_version": model_version, "details": details}
                if len(json.dumps(payload)) > MAX_EVIDENCE_BYTES:
                    payload["details"] = {"truncated": True, "artifact_ref": "agent_events.jsonl",
                                          "evidence_id": evidence_id}
                self.outbox.enqueue(payload)
            return evidence_id

    # --- main loop -----------------------------------------------------------------
    def step(self) -> float:
        """One poll. Returns seconds to wait before the next poll."""
        try:
            status, session, _ = self.client.session()
        except httpx.HTTPError as exc:
            self.log("FETCH", "TRANSPORT_ERROR", {"error": type(exc).__name__}, None, central=False)
            return self.s.poll_seconds
        if status != 200 or not isinstance(session, dict):
            self.log("ERROR", f"SESSION_HTTP_{status}", {"body": session}, None, central=False)
            return self.s.poll_seconds
        wait = session.get("poll_seconds") or self.s.poll_seconds
        if session.get("session_id") != self.s.session_id:
            self.log("ERROR", "SESSION_MISMATCH", {"expected": self.s.session_id,
                                                   "got": session.get("session_id")}, None, central=False)
            return wait
        phase = session.get("phase")
        self.state.update(state=phase)
        if phase == "WAITING":
            self.warm_up()
        elif phase == "OPEN":
            self.handle_open(session)
        elif phase == "CLOSED":
            self.recover_receipt(session)
        elif phase == "FINISHED":
            self.finish()
        return wait

    def run_forever(self, stop: threading.Event) -> None:
        threading.Thread(target=self._outbox_loop, args=(stop,), daemon=True).start()
        while not stop.is_set():
            try:
                wait = self.step()
            except Exception as exc:  # keep listening whatever happens
                self.log("ERROR", "UNHANDLED", {"error": repr(exc)[:500]}, None)
                wait = self.s.poll_seconds
            stop.wait(wait)

    def _outbox_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.outbox.flush()
            except Exception:  # never let evidence upload crash the agent
                pass
            stop.wait(2)

    # --- phases --------------------------------------------------------------------
    def warm_up(self) -> None:
        if self.meta.data["warmed"]:
            return
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("bars"), list):
            result = self.history.apply(body["bars"])
            self.meta.data["warmed"] = True
            self.meta.save()
            self.log("FETCH", "WARMUP", {"bars": len(body["bars"]), "valid": len(result.valid),
                                         "quarantined": len(result.quarantined)}, None, central=False)

    def handle_open(self, session: dict) -> None:
        eid = session["event_id"]
        d = self.decisions.data.get(eid)
        if d and d["status"] in ("ACCEPTED", "FAILED"):
            return                                              # one decision per event
        if d and d["status"] == "PENDING":
            self.submit(eid, session.get("deadline_utc"))       # identical payload after restart
            return
        t0 = time.monotonic()
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status != 200 or not isinstance(body, dict):
            self.log("FETCH", f"HTTP_{status}", {}, eid, central=False)
            return
        ident = (body.get("session_id"), body.get("event_id"), body.get("as_of"))
        if ident != (session["session_id"], eid, session["as_of"]):
            self.log("FETCH", "IDENTITY_MISMATCH_DISCARDED",
                     {"session": [session["session_id"], eid, session["as_of"]], "bars": list(ident)},
                     eid, central=False)
            return
        self.log("FETCH", "OK", {"bars": len(body.get("bars") or [])}, eid, central=False)
        envelope = self.decide(session, body.get("bars"))
        self.decisions.data[eid] = {"status": "PENDING", "envelope": envelope, "attempts": 0,
                                    "receipt": None, "created_at": iso(utcnow())}
        self.decisions.save()                                   # persisted BEFORE the POST
        path = latest_prediction_path(self.s.evidence_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(envelope, indent=1), encoding="utf-8")
        self.state.update(last_event_id=eid)
        self.submit(eid, session.get("deadline_utc"))
        metrics.LATENCY.observe(time.monotonic() - t0)
        metrics.LAST_EVENT.set(time.time())
        self.maybe_retrain(eid)

    def recover_receipt(self, session: dict) -> None:
        """CLOSED: an identical retry of a possibly-accepted payload may recover the receipt."""
        for eid, d in self.decisions.data.items():
            if d["status"] == "PENDING" and not d.get("recovery_tried"):
                d["recovery_tried"] = True
                self.decisions.save()
                self.submit(eid, None, single=True)

    def finish(self) -> None:
        if self.meta.data.get("finished"):
            return
        status, body, _ = self.client.bars(self.s.bars_limit)
        if status == 200 and isinstance(body, dict) and isinstance(body.get("bars"), list):
            self.history.apply(body["bars"])
            self.settle_perf()
        self.meta.data["finished"] = True
        self.meta.save()
        self.log("FETCH", "FINISHED_SETTLED", {"matured": sum(1 for r in self.perf.data.values()
                                                              if "y" in r)}, None, central=False)

    # --- tools ---------------------------------------------------------------------
    def decide(self, session: dict, raw_bars) -> dict:
        eid, as_of = session["event_id"], session["as_of"]
        snap = self.ev / "snapshots" / f"{eid}.json"
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps({"received_at": iso(utcnow()), "bars": raw_bars}), encoding="utf-8")

        bars = raw_bars if isinstance(raw_bars, list) else []
        dsha = data_sha256(bars) if bars else None
        result = self.history.apply(bars)
        metrics.QUARANTINED_BARS.set(len(result.quarantined))
        if result.quarantined or not bars:
            metrics.VALIDATION_FAILURES.inc()
            self.log("VALIDATE", "FAILED", {
                "quarantined": [{"date": q.bar.get("date") if isinstance(q.bar, dict) else None,
                                 "reasons": list(q.reasons)} for q in result.quarantined][:50],
                "valid": len(result.valid), "snapshot_ref": str(snap)}, eid, central=True)
        else:
            self.log("VALIDATE", "OK", {"valid": len(result.valid)}, eid, central=False)
        self.settle_perf()

        as_of_ok = dsha is not None and any(b["date"] == as_of for b in result.valid)
        drift = self.drift_check(eid, as_of_ok)

        model, manifest = self.state.model, self.state.manifest
        env = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": session["session_id"],
               "event_id": eid, "symbol": session.get("symbol", "NVDA"), "as_of": as_of,
               "target_date": session.get("next_session"), "status": "PREDICTED", "direction": None,
               "probability_up": None,
               "model_version": manifest["model_version"] if manifest else None,
               "model_sha256": manifest["model_sha256"] if manifest else None,
               "trained_through": manifest["trained_through"] if manifest else None,
               "data_sha256": dsha, "drift_detected": bool(drift["detected"]), "reason_code": "OK"}
        if not as_of_ok:
            reason = "INVALID_DATA"
        elif model is None or manifest["trained_through"] > as_of:
            reason = "MODEL_UNAVAILABLE"
        else:
            reason = None
        if reason:
            env.update(status="ABSTAINED", direction=None, probability_up=None, reason_code=reason)
            self.log("ABSTAIN", reason, {"as_of": as_of, "data_sha256": dsha}, eid)
            return env
        history = [b for b in self.history.bars if b["date"] <= as_of]
        feats = feature_frame(history)
        labels = make_labels(validate_bars(history))
        base = baseline_at(labels, as_of)
        p = round(predict_proba(model, feats.loc[as_of], base), 6)
        env.update(direction="UP" if p > 0.5 else "DOWN", probability_up=p)
        self.perf.data[eid] = {"as_of": as_of, "target_date": env["target_date"], "p": p, "baseline": base}
        self.perf.save()
        self.log("PREDICT", "OK", {"probability_up": p, "baseline": base,
                                   "features": {k: round(float(v), 6) for k, v in feats.loc[as_of].items()}},
                 eid, central=False)
        return env

    def drift_check(self, eid: str, as_of_ok: bool) -> dict:
        if not as_of_ok:
            out = {"result": "SKIPPED_INVALID_DATA", "detected": self.meta.data["drift_active"],
                   "actionable": False, "reason": "data-quality failure is not drift"}
            self.log("DRIFT_CHECK", out["result"], out, eid)
            return out
        data = data_drift(self.history.bars)
        matured = [r for r in self.perf.data.values() if "y" in r]
        perf = performance_drift(matured)
        detected = bool(data["detected"] or perf["detected"])
        actionable = detected and not self.meta.data["drift_active"]   # new alert only
        self.meta.data["drift_active"] = detected
        if actionable:
            self.meta.data["pending_retrain"] = True
        self.meta.save()
        metrics.DRIFT_DETECTED.set(int(detected))
        self.state.update(drift_detected=detected)
        out = {"result": "DETECTED" if detected else "OK", "detected": detected, "actionable": actionable,
               "statistic": data.get("statistic"), "threshold": policy.DRIFT_P_VALUE,
               "p_value": data.get("p_value"), "data": data, "performance": perf}
        out["evidence_id"] = self.log("DRIFT_CHECK", out["result"], out, eid)
        if actionable:
            self.meta.data["trigger_evidence_id"] = out["evidence_id"]
            self.meta.save()
        return out

    def settle_perf(self) -> None:
        closes = {b["date"]: b["close"] for b in self.history.bars}
        changed = False
        for r in self.perf.data.values():
            if "y" not in r and r["as_of"] in closes and r["target_date"] in closes:
                r["y"] = int(closes[r["target_date"]] > closes[r["as_of"]])
                changed = True
        if changed:
            self.perf.save()

    def submit(self, eid: str, deadline_utc: str | None, single: bool = False) -> None:
        d = self.decisions.data[eid]
        env = d["envelope"]
        deadline = parse_iso(deadline_utc)
        while True:
            d["attempts"] += 1
            try:
                status, body, headers = self.client.post_prediction(env)
                error = None if status in (200, 201) else json.dumps(body)
            except httpx.HTTPError as exc:
                status, body, headers, error = None, None, {}, f"transport: {type(exc).__name__}"
            append_jsonl(self.ev / "predictions.jsonl", {
                "timestamp_utc": iso(utcnow()), "roll_no": self.s.roll_no,
                "session_id": env["session_id"], "event_id": eid, "attempt_no": d["attempts"],
                "payload": env, "http_status": status,
                "receipt": body if status in (200, 201) else None, "error": error})
            if status in (200, 201):
                d.update(status="ACCEPTED", receipt=body)
                self.decisions.save()
                metrics.PREDICTIONS.labels(status=env["status"]).inc()
                self.state.update(last_receipt_id=body.get("receipt_id"))
                self.log("SUBMIT", "ACCEPTED", {"http_status": status, "receipt": body,
                                                "attempts": d["attempts"]}, eid)
                return
            metrics.SUBMISSION_FAILURES.inc()
            if status in FINAL_CODES or (status is not None and 400 <= status < 500 and status != 429):
                kind = {401: "CONFIG_ERROR", 403: "CONFIG_ERROR", 422: "CONTRACT_ERROR",
                        409: "CLOSED_OR_CONFLICT"}.get(status, "CLIENT_ERROR")
                d.update(status="FAILED", failure=kind)
                self.decisions.save()
                self.log("ERROR", kind, {"http_status": status, "body": body}, eid)
                return
            self.decisions.save()
            if single:
                return
            retry_after = headers.get("Retry-After") if headers else None
            wait = float(retry_after) if retry_after else min(0.5 * 2 ** d["attempts"], 5.0)
            if deadline and (utcnow().timestamp() + wait) >= deadline.timestamp():
                self.log("SUBMIT", "GAVE_UP_AT_DEADLINE", {"attempts": d["attempts"],
                                                          "last_status": status}, eid)
                return
            self.sleep(wait)

    def maybe_retrain(self, eid: str) -> None:
        if not self.meta.data.get("pending_retrain"):
            return
        if self.retrain_thread and self.retrain_thread.is_alive():
            return
        trigger = self.meta.data.get("trigger_evidence_id")
        self.meta.data["pending_retrain"] = False
        self.meta.save()
        self.log("RETRAIN_REQUESTED", "STARTED", {"trigger_evidence_id": trigger,
                                                  "history_bars": len(self.history.bars)}, eid)
        bars = list(self.history.bars)
        if self.background_retrain:
            self.retrain_thread = threading.Thread(target=self.retrain, args=(eid, bars, trigger),
                                                   daemon=True)
            self.retrain_thread.start()
        else:
            self.retrain(eid, bars, trigger)

    def retrain(self, eid: str, bars: list, trigger: str | None) -> None:
        self.state.update(state="RETRAINING")
        old = self.state.manifest
        try:
            result = self.trainer(bars, f"drift alert {trigger}")
        except Exception as exc:
            metrics.RETRAINS.labels(outcome="failed").inc()
            self.log("TRAIN", "FAILED", {"error": repr(exc)[:500], "trigger_evidence_id": trigger}, eid)
            return
        if result.get("blocked"):
            metrics.RETRAIN_BLOCKED.inc()
            self.meta.data["pending_retrain"] = True              # resume automatically later
            self.meta.save()
            self.log("TRAIN", "BLOCKED_INSUFFICIENT_DATA", {**result["report"],
                                                            "trigger_evidence_id": trigger}, eid)
            return
        cand = result["candidate"]
        self.log("TRAIN", "OK", {"trigger_evidence_id": trigger, "candidate_version": result["version"],
                                 "data_sha256": cand.get("data_sha256"),
                                 "label_cutoff": cand.get("trained_through"),
                                 "mlflow_run_id": cand.get("mlflow_run_id"),
                                 "metrics": cand.get("validation_metrics")}, eid)
        self.log("QUALITY_CHECK", "PASS" if result["promoted"] else "FAIL",
                 {"gate": result["gate"], "candidate_metrics": cand.get("validation_metrics"),
                  "holdout": cand.get("holdout")}, eid)
        if result["promoted"]:
            self.state.reload()
            serving = self.state.manifest or {}
            metrics.RETRAINS.labels(outcome="promoted").inc()
            self.log("PROMOTE", "SERVING", {
                "old_version": old and old["model_version"], "old_sha256": old and old["model_sha256"],
                "new_version": result["version"], "new_sha256": cand["model_sha256"],
                "serving_version_after_reload": serving.get("model_version"),
                "serving_sha256_after_reload": serving.get("model_sha256")}, eid)
        else:
            metrics.RETRAINS.labels(outcome="rejected").inc()
            self.log("REJECT", "INCUMBENT_KEPT", {
                "candidate_version": result["version"], "incumbent_version": old and old["model_version"],
                "failed_checks": [k for k, v in result["gate"]["checks"].items() if not v]}, eid)
        self.state.update(state="OPEN")
