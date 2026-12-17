"""Integration tests for CustomerSupportAgent pipeline, memory, and FastAPI endpoints."""

from fastapi.testclient import TestClient

from src.api import create_app


def test_agent_order_lookup_and_conversation_context(tmp_path):
    app = create_app(str(tmp_path / "api_test.db"))
    client = TestClient(app)

    # Turn 1: Ask about ORD-1001
    r1 = client.post("/chat", json={"session_id": "sess-1", "message": "Check status of ORD-1001"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert "Shipped" in d1["reply"]
    assert "TRK-99881122" in d1["reply"]
    assert d1["escalated"] is False

    # Turn 2: Follow-up without repeating ORD-1001 (uses conversation memory)
    r2 = client.post("/chat", json={"session_id": "sess-1", "message": "What is its tracking number and delivery estimate?"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert "ORD-1001" in d2["reply"]
    assert "TRK-99881122" in d2["reply"]


def test_agent_auto_escalates_delayed_order_and_handles_unknown_safely(tmp_path):
    app = create_app(str(tmp_path / "api_test2.db"))
    client = TestClient(app)

    # Delayed order ORD-1004 triggers escalation ticket
    r_delay = client.post("/chat", json={"session_id": "sess-2", "message": "Where is my order ORD-1004?"})
    assert r_delay.status_code == 200
    d_delay = r_delay.json()
    assert d_delay["escalated"] is True
    assert "TKT-" in d_delay["reply"]

    # Unknown out-of-scope question does not hallucinate
    r_unk = client.post("/chat", json={"session_id": "sess-3", "message": "Can you write a poem about dinosaurs?"})
    assert r_unk.status_code == 200
    assert "don't have verified information" in r_unk.json()["reply"].lower()


def test_health_and_order_endpoints(tmp_path):
    app = create_app(str(tmp_path / "api_test3.db"))
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/orders/ORD-1003").status_code == 200
    assert client.get("/orders/ORD-0000").status_code == 404
