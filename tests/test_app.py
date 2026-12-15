from fastapi.testclient import TestClient

from app.main import app


def test_health_and_frontend_served():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert "Ava" in client.get("/").text
        assert client.get("/app.js").status_code == 200
        assert client.get("/vad-worklet.js").status_code == 200


def test_ws_refuses_without_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with TestClient(app) as client:
        client.app.state.settings = client.app.state.settings.__class__(groq_api_key="")
        with client.websocket_connect("/ws/call") as ws:
            assert "GROQ_API_KEY" in ws.receive_json()["message"]
