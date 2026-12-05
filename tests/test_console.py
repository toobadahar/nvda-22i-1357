from fastapi.testclient import TestClient

from src.api import create_app
from src.config import load_settings
from src.console import AgentController, add_console
from src.mock_server import MockMarket, create_app as mock_app
from src.serving import ServingState
from tests.test_model import synthetic_bars


def setup(tmp_path, monkeypatch, password="pw"):
    if password:
        monkeypatch.setenv("CONSOLE_PASSWORD", password)
    else:
        monkeypatch.delenv("CONSOLE_PASSWORD", raising=False)
    settings = load_settings({"ROLL_NO": "22I-1357", "EVIDENCE_PATH": str(tmp_path / "ev")})
    state = ServingState(str(tmp_path / "models"), settings.roll_no)
    market = MockMarket(synthetic_bars(320), 3, session_id="sir-01", token="tok")
    controller = AgentController(settings, state,
                                 http_factory=lambda url: TestClient(mock_app(market), base_url=url))
    app = create_app(settings, state)
    add_console(app, controller)
    return TestClient(app), controller


def body(**kw):
    return {"market_api_url": "http://sir.test", "session_id": "sir-01", "token": "tok",
            "password": "pw", **kw}


def test_page_and_info_never_expose_token(tmp_path, monkeypatch):
    client, _ = setup(tmp_path, monkeypatch)
    assert "Connect to market API" in client.get("/").text
    assert client.get("/console/info").json()["mode"] == "offline"


def test_optional_password_is_enforced_when_set(tmp_path, monkeypatch):
    client, controller = setup(tmp_path, monkeypatch)
    assert client.get("/console/info").json()["password_required"] is True
    assert client.post("/console/connect", json=body(password="nope")).status_code == 401
    assert controller.agent is None


def test_no_password_needed_by_default(tmp_path, monkeypatch):
    client, controller = setup(tmp_path, monkeypatch, password=None)
    assert client.get("/console/info").json()["password_required"] is False
    r = client.post("/console/connect", json=body(password=""))
    assert r.status_code == 200 and controller.agent is not None
    controller.stop.set()


def test_bad_url_token_or_session_is_rejected_without_switching(tmp_path, monkeypatch):
    client, controller = setup(tmp_path, monkeypatch)
    assert client.post("/console/connect", json=body(market_api_url="http://x/v1")).status_code == 422
    assert client.post("/console/connect", json=body(token="wrong")).status_code == 400
    assert client.post("/console/connect", json=body(session_id="other")).status_code == 400
    assert controller.agent is None


def test_valid_connection_starts_agent_and_hides_token(tmp_path, monkeypatch):
    client, controller = setup(tmp_path, monkeypatch)
    r = client.post("/console/connect", json=body())
    assert r.status_code == 200 and r.json()["ok"]
    assert "tok" not in r.text and controller.agent is not None
    assert controller.info()["session_id"] == "sir-01" and controller.settings.is_replay
    controller.stop.set()
