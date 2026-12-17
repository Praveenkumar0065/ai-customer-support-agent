"""Tests for PolicyVectorStore RAG retrieval, SQLite orders, and ToolRegistry."""

from pathlib import Path

from src.db import SupportDatabase
from src.rag import PolicyVectorStore
from src.tools import ToolRegistry

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def test_policy_vector_store_retrieves_relevant_chunks():
    store = PolicyVectorStore(POLICIES_DIR)
    matches = store.search("How many days do I have to return a defective item?")
    assert len(matches) > 0
    assert any("returns.md" == m.source for m in matches)


def test_policy_vector_store_rejects_out_of_scope_queries():
    store = PolicyVectorStore(POLICIES_DIR)
    matches = store.search("What is the capital of Mars and quantum entanglement?")
    assert matches == []


def test_tool_registry_order_and_escalation(tmp_path):
    db = SupportDatabase(tmp_path / "test.db")
    store = PolicyVectorStore(POLICIES_DIR)
    tools = ToolRegistry(db=db, vector_store=store)

    res = tools.execute("get_order_status", {"order_id": "ORD-1001"})
    assert res["found"] is True
    assert res["order"]["status"] == "Shipped"
    assert res["order"]["tracking_number"] == "TRK-99881122"

    missing = tools.execute("get_order_status", {"order_id": "ORD-9999"})
    assert missing["found"] is False

    esc = tools.execute(
        "escalate_to_human",
        {"session_id": "s1", "reason": "Damaged package", "order_id": "ORD-1001", "priority": "high"},
    )
    assert esc["escalated"] is True
    assert esc["ticket"]["ticket_id"].startswith("TKT-")
