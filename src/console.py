"""Operator console: a live status page plus a password-protected 'Connect' window.

The agent still starts automatically from .env (no manual click needed). The window lets an operator
point the running agent at another market API URL/session. The connection is probed before switching;
the token is never echoed, logged or written to disk. CONSOLE_PASSWORD is optional: if set in .env,
the window also asks for it.
"""

import hmac
import os
import threading
import time
from dataclasses import replace

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.config import Settings
from src.serving import ServingState

MAX_FAILURES, LOCKOUT_S = 5, 60


class AgentController:
    """Owns the running agent thread; can restart it with new connection settings."""

    def __init__(self, settings: Settings, state: ServingState, http_factory=None):
        self.settings = settings
        self.state = state
        self.http_factory = http_factory or (lambda url: httpx.Client(base_url=url, timeout=10))
        self.stop: threading.Event | None = None
        self.agent = None
        self.lock = threading.Lock()

    def start(self, settings: Settings) -> None:
        from src.agent import Agent
        with self.lock:
            if self.stop:
                self.stop.set()                       # old agent exits after its current step
            self.settings = settings
            self.stop = threading.Event()
            self.agent = Agent(settings, self.state, self.http_factory(settings.market_api_url))
            threading.Thread(target=self.agent.run_forever, args=(self.stop,), daemon=True,
                             name=f"agent-{settings.session_id}").start()

    def info(self) -> dict:
        s = self.settings
        return {"mode": s.data_mode, "connected": self.agent is not None,
                "market_api_url": s.market_api_url or None, "session_id": s.session_id or None}


def probe(http: httpx.Client, token: str, session_id: str) -> tuple[bool, str]:
    try:
        r = http.get("/v1/session", headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        return False, f"cannot reach market API ({type(exc).__name__})"
    if r.status_code != 200:
        return False, f"market API answered HTTP {r.status_code}"
    got = (r.json() or {}).get("session_id")
    if got != session_id:
        return False, f"session mismatch: server reports {got!r}"
    return True, "ok"


def add_console(app: FastAPI, controller: AgentController) -> None:
    failures = {"n": 0, "until": 0.0}

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.get("/console/info")
    def info():
        return {**controller.info(), "password_required": bool(os.environ.get("CONSOLE_PASSWORD"))}

    @app.post("/console/connect")
    async def connect(request: Request):
        expected = os.environ.get("CONSOLE_PASSWORD", "")
        if time.time() < failures["until"]:
            return JSONResponse({"ok": False, "message": "too many attempts, wait a minute"}, 429)
        body = await request.json()
        if expected and not hmac.compare_digest(str(body.get("password", "")), expected):
            failures["n"] += 1
            if failures["n"] >= MAX_FAILURES:
                failures.update(n=0, until=time.time() + LOCKOUT_S)
            return JSONResponse({"ok": False, "message": "wrong console password"}, 401)
        failures["n"] = 0
        url = str(body.get("market_api_url", "")).strip().rstrip("/")
        token, session_id = str(body.get("token", "")).strip(), str(body.get("session_id", "")).strip()
        if not url.startswith(("http://", "https://")) or url.endswith("/v1"):
            return JSONResponse({"ok": False, "message": "URL must be http(s):// base URL without /v1"}, 422)
        if not token or not session_id:
            return JSONResponse({"ok": False, "message": "token and session ID are required"}, 422)
        ok, msg = probe(controller.http_factory(url), token, session_id)
        if not ok:
            return JSONResponse({"ok": False, "message": msg}, 400)
        controller.start(replace(controller.settings, data_mode="replay", market_api_url=url,
                                 market_api_token=token, session_id=session_id))
        return {"ok": True, "message": f"connected to session {session_id}; agent restarted",
                **controller.info()}


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA Market Intelligence</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}
 main{max-width:880px;margin:0 auto;padding:24px}
 h1{font-size:22px;margin:0 0 4px} .sub{color:#94a3b8;margin:0 0 20px;font-size:14px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
 .card{background:#1e293b;border-radius:10px;padding:14px}
 .k{color:#94a3b8;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
 .v{font-size:20px;margin-top:4px;word-break:break-all}
 .UP{color:#4ade80} .DOWN{color:#f87171} .warn{color:#fbbf24}
 button{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:15px;cursor:pointer}
 dialog{border:0;border-radius:12px;background:#1e293b;color:#e2e8f0;width:min(420px,90vw)}
 label{display:block;font-size:13px;color:#94a3b8;margin-top:10px}
 input{width:100%;box-sizing:border-box;padding:9px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#e2e8f0}
 #msg{margin-top:10px;font-size:14px} .row{display:flex;gap:8px;justify-content:flex-end;margin-top:16px}
 pre{background:#1e293b;border-radius:10px;padding:12px;overflow:auto;font-size:12px}
</style></head><body><main>
<h1>NVDA Market Intelligence</h1>
<p class="sub">Next-session direction probability &middot; research simulation, not investment advice &middot; auto-refresh 5 s</p>
<div class="grid">
 <div class="card"><div class="k">Latest prediction</div><div class="v" id="dir">-</div></div>
 <div class="card"><div class="k">P(up)</div><div class="v" id="p">-</div></div>
 <div class="card"><div class="k">Event / as of</div><div class="v" id="ev">-</div></div>
 <div class="card"><div class="k">Agent state</div><div class="v" id="st">-</div></div>
 <div class="card"><div class="k">Model</div><div class="v" id="mv">-</div></div>
 <div class="card"><div class="k">Drift</div><div class="v" id="dr">-</div></div>
 <div class="card"><div class="k">Market API</div><div class="v" id="url" style="font-size:14px">-</div></div>
 <div class="card"><div class="k">Last receipt</div><div class="v" id="rc" style="font-size:13px">-</div></div>
</div>
<p style="margin-top:18px"><button id="open">Connect to market API&hellip;</button></p>
<pre id="env">no prediction yet</pre>
<dialog id="dlg"><form id="f" method="dialog">
 <h2 style="margin:0">Connect to market API</h2>
 <label>Market API base URL (without /v1)<input name="market_api_url" placeholder="https://host:port" required></label>
 <label>Session ID<input name="session_id" required></label>
 <label>Bearer token<input name="token" type="password" autocomplete="off" required></label>
 <label id="pwl" style="display:none">Console password<input name="password" type="password" autocomplete="off"></label>
 <div id="msg"></div>
 <div class="row"><button type="button" id="cancel" style="background:#475569">Cancel</button><button type="submit">Test &amp; connect</button></div>
</form></dialog>
<script>
const $=id=>document.getElementById(id);
async function j(u){const r=await fetch(u);return r.ok?r.json():null}
async function refresh(){
 const s=await j('/agent/status'), p=await j('/prediction/latest'), c=await j('/console/info');
 if(s){$('st').textContent=s.state;$('mv').textContent=s.model_version||'-';
  $('dr').textContent=s.drift_detected?'DETECTED':'no';$('dr').className='v '+(s.drift_detected?'warn':'');
  $('rc').textContent=s.last_receipt_id||'-'}
 if(c){$('pwl').style.display=c.password_required?'block':'none';
  $('url').textContent=c.market_api_url?(c.market_api_url+' / '+c.session_id):'offline (no API)'}
 if(p){$('dir').textContent=p.direction||p.reason_code;$('dir').className='v '+(p.direction||'warn');
  $('p').textContent=p.probability_up==null?'-':p.probability_up.toFixed(3);
  $('ev').textContent=p.event_id+' / '+p.as_of;$('env').textContent=JSON.stringify(p,null,1)}
}
$('open').onclick=()=>{$('msg').textContent='';$('dlg').showModal()};
$('cancel').onclick=()=>$('dlg').close();
$('f').onsubmit=async e=>{e.preventDefault();$('msg').textContent='testing connection...';
 const body=Object.fromEntries(new FormData(e.target));
 const r=await fetch('/console/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const d=await r.json();$('msg').textContent=d.message;$('msg').style.color=d.ok?'#4ade80':'#f87171';
 if(d.ok){e.target.reset();setTimeout(()=>$('dlg').close(),1200);refresh()}};
refresh();setInterval(refresh,5000);
</script></main></body></html>"""
