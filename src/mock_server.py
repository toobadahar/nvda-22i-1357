"""Mock of the instructor market API (README contract v1/v2) for development only.

Replays the tail of a local CSV (the CLI first extends it with synthetic future sessions).
Scenarios are keyed by event number (1-based):
  malformed  -> the newly released bar has close=null (next event shows it repaired)
  e503 / e429 -> the next prediction POST fails once with 503 / 429 (Retry-After: 1)
  stale      -> the event is CLOSED before the agent can submit (expect 409)
  shift      -> from this event on, returns are x3 and volume x4 (volatility/volume shift)

Run: python -m src.mock_server --csv data/nvda.csv --events 40 --port 9000 [--auto 20]
"""

import argparse
import copy
import math
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse

from src.data import load_csv, validate_bars

REQUIRED_PRED = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                 "target_date", "status", "direction", "probability_up", "model_version",
                 "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}
REQUIRED_EVIDENCE = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                     "timestamp_utc", "action", "outcome", "model_version", "details"}


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def shifted(bars: list[dict], start: int, ret_mult=3.0, vol_mult=4.0) -> list[dict]:
    out = copy.deepcopy(bars)
    for j in range(start, len(out)):
        r = math.log(bars[j]["close"] / bars[j - 1]["close"])
        new_close = out[j - 1]["close"] * math.exp(ret_mult * r)
        f = new_close / bars[j]["close"]
        for k in ("open", "high", "low", "close"):
            out[j][k] = round(bars[j][k] * f, 4)
        out[j]["volume"] = int(bars[j]["volume"] * vol_mult)
    return out


class MockMarket:
    def __init__(self, bars: list[dict], events: int, scenarios: dict[int, str] | None = None,
                 session_id="mock-01", token="mock-token", window_s=90, poll_s=1):
        self.series = bars
        self.events = events
        self.warm = len(bars) - events - 1       # last bar is only revealed at FINISHED
        self.scenarios = scenarios or {}
        self.session_id, self.token, self.window_s, self.poll_s = session_id, token, window_s, poll_s
        self.i = 0                                # 0 = WAITING, 1..events = OPEN/CLOSED, events+1 = FINISHED
        self.phase = "WAITING"
        self.deadline = None
        self.fail_next: list[int] = []
        self.predictions: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.posts: list[dict] = []
        self.lock = threading.Lock()
        shift_at = [k for k, v in self.scenarios.items() if v == "shift"]
        if shift_at:
            self.series = shifted(bars, self.warm + min(shift_at) - 1)

    # --- control -----------------------------------------------------------------
    @property
    def event_id(self):
        return f"evt-{self.i:04d}" if self.phase in ("OPEN", "CLOSED") else None

    def advance(self) -> None:
        with self.lock:
            self.i += 1
            if self.i > self.events:
                self.phase, self.deadline = "FINISHED", None
                return
            self.phase = "OPEN"
            self.deadline = datetime.now(UTC) + timedelta(seconds=self.window_s)
            s = self.scenarios.get(self.i)
            if s == "e503":
                self.fail_next.append(503)
            elif s == "e429":
                self.fail_next.append(429)
            elif s == "stale":
                self.phase = "CLOSED"

    def close(self) -> None:
        with self.lock:
            if self.phase == "OPEN":
                self.phase = "CLOSED"

    # --- views -------------------------------------------------------------------
    def visible(self) -> list[dict]:
        n = self.warm + (min(self.i, self.events + 1) if self.i else 0)
        bars = copy.deepcopy(self.series[:n])
        if self.phase in ("OPEN", "CLOSED") and self.scenarios.get(self.i) == "malformed":
            bars[-1]["close"] = None
        return bars

    def as_of(self):
        return self.series[self.warm + self.i - 1]["date"] if self.i else None

    def session(self) -> dict:
        nxt = self.series[self.warm + self.i]["date"] if self.phase in ("OPEN", "CLOSED") else None
        return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "as_of": self.as_of(), "next_session": nxt, "event_id": self.event_id,
                "deadline_utc": _iso(self.deadline) if self.deadline and self.phase != "FINISHED" else None,
                "poll_seconds": self.poll_s, "evidence_deadline_utc": None}


def extend(bars: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Append n synthetic future sessions (bootstrapped historical returns, business days),
    so a model trained on the full CSV is not ahead of the replay dates."""
    import random
    from datetime import date
    rng = random.Random(seed)
    rets = [math.log(b["close"] / a["close"]) for a, b in zip(bars, bars[1:], strict=False)]
    vols = [b["volume"] for b in bars[-250:]]
    out, d = list(bars), date.fromisoformat(bars[-1]["date"])
    for _ in range(n):
        d += timedelta(days=3 if d.weekday() == 4 else 1)
        prev = out[-1]["close"]
        close = prev * math.exp(rng.choice(rets))
        o = prev * (1 + rng.gauss(0, 0.003))
        out.append({"date": d.isoformat(), "open": round(o, 4), "high": round(max(o, close) * 1.01, 4),
                    "low": round(min(o, close) * 0.99, 4), "close": round(close, 4),
                    "volume": int(rng.choice(vols))})
    return out


def create_app(m: MockMarket) -> FastAPI:
    app = FastAPI(title="mock market")

    def auth(authorization: str | None):
        if authorization != f"Bearer {m.token}":
            return JSONResponse({"error_code": "UNAUTHORIZED", "message": "bad token"}, status_code=401)
        return None

    @app.get("/v1/session")
    def session(authorization: str | None = Header(None)):
        return auth(authorization) or m.session()

    @app.get("/v1/bars")
    def bars(limit: int = Query(750, ge=1, le=1500), authorization: str | None = Header(None)):
        if err := auth(authorization):
            return err
        return {"session_id": m.session_id, "event_id": m.event_id, "as_of": m.as_of(),
                "bars": m.visible()[-limit:]}

    @app.post("/v1/predictions")
    async def predictions(request: Request, authorization: str | None = Header(None)):
        if err := auth(authorization):
            return err
        payload = await request.json()
        with m.lock:
            m.posts.append(payload)
            if m.fail_next:
                code = m.fail_next.pop(0)
                headers = {"Retry-After": "1"} if code == 429 else {}
                return JSONResponse({"error_code": str(code), "message": "injected"}, code, headers)
            if not isinstance(payload, dict) or set(payload) != REQUIRED_PRED:
                return JSONResponse({"error_code": "INVALID", "message": "schema"}, status_code=422)
            eid = payload["event_id"]
            if eid in m.predictions:
                prev = m.predictions[eid]
                if prev["payload"] == payload:
                    return JSONResponse(prev["receipt"], status_code=200)
                return JSONResponse({"error_code": "CONFLICT", "message": "different payload"}, 409)
            if m.phase != "OPEN" or eid != m.event_id:
                return JSONResponse({"error_code": "CLOSED", "message": "event not open"}, 409)
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(datetime.now(UTC)),
                       "status": "ACCEPTED"}
            m.predictions[eid] = {"payload": payload, "receipt": receipt}
            return JSONResponse(receipt, status_code=201)

    @app.post("/v1/agent-events")
    async def agent_events(request: Request, authorization: str | None = Header(None)):
        if err := auth(authorization):
            return err
        body = await request.body()
        if len(body) > 64 * 1024:
            return JSONResponse({"error_code": "TOO_LARGE", "message": "64 KiB"}, status_code=413)
        payload = await request.json()
        if not isinstance(payload, dict) or set(payload) != REQUIRED_EVIDENCE:
            return JSONResponse({"error_code": "INVALID", "message": "schema"}, status_code=422)
        with m.lock:
            prev = m.evidence.get(payload["evidence_id"])
            if prev:
                code = 200 if prev["payload"] == payload else 409
                return JSONResponse(prev["receipt"] if code == 200 else {"error_code": "CONFLICT"}, code)
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(datetime.now(UTC)),
                       "status": "ACCEPTED"}
            m.evidence[payload["evidence_id"]] = {"payload": payload, "receipt": receipt}
            return JSONResponse(receipt, status_code=201)

    @app.post("/mock/advance")
    def advance():
        m.advance()
        return m.session()

    @app.post("/mock/close")
    def close():
        m.close()
        return m.session()

    return app


def parse_scenarios(text: str) -> dict[int, str]:
    """'5:malformed,8:e503,10:shift' -> {5: 'malformed', 8: 'e503', 10: 'shift'}"""
    out = {}
    for part in filter(None, text.split(",")):
        k, v = part.split(":")
        out[int(k)] = v.strip()
    return out


def auto_advance(m: MockMarket, open_s: float, gap_s: float = 2) -> None:
    time.sleep(gap_s * 3)
    while m.phase != "FINISHED":
        m.advance()
        time.sleep(open_s)
        m.close()
        time.sleep(gap_s)


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/nvda.csv")
    ap.add_argument("--events", type=int, default=40)
    ap.add_argument("--scenarios", default="5:malformed,8:e503,9:e429,12:stale,15:shift")
    ap.add_argument("--token", default="mock-token")
    ap.add_argument("--session", default="mock-01")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--auto", type=float, default=15, help="seconds each event stays OPEN (0 = manual)")
    a = ap.parse_args()
    history = validate_bars(load_csv(a.csv)).valid
    market = MockMarket(extend(history, a.events + 1), a.events, parse_scenarios(a.scenarios),
                        a.session, a.token, window_s=int(a.auto or 90))
    if a.auto:
        threading.Thread(target=auto_advance, args=(market, a.auto), daemon=True).start()
    uvicorn.run(create_app(market), host="0.0.0.0", port=a.port, log_level="warning")
