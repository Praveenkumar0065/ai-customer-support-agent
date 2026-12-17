"""SQLite persistence for orders, escalation tickets, and conversation history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class SupportDatabase:
    """Thread-safe SQLite wrapper for customer support orders, tickets, and memory."""

    def __init__(self, db_path: str | Path = "support_agent.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()
        self.seed_sample_orders()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    customer_email TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    status TEXT NOT NULL,
                    tracking_number TEXT,
                    estimated_delivery TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    order_id TEXT,
                    reason TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_trace_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def seed_sample_orders(self) -> None:
        """Insert default orders if the orders table is empty."""
        sample_orders = [
            (
                "ORD-1001", "Praveen Kumar", "praveen@example.com",
                "Mechanical Keyboard Pro", 129.99, "Shipped",
                "TRK-99881122", "2026-12-20", "2026-12-17T10:30:00Z",
            ),
            (
                "ORD-1002", "Praveen Kumar", "praveen@example.com",
                "USB-C Hub 8-in-1", 44.50, "Processing",
                None, "2026-12-22", "2026-12-17T12:00:00Z",
            ),
            (
                "ORD-1003", "Ananya Sharma", "ananya@example.com",
                "Noise-Cancelling Headphones", 219.00, "Delivered",
                "TRK-77441100", "2026-12-12", "2026-12-12T16:45:00Z",
            ),
            (
                "ORD-1004", "Rahul Verma", "rahul@example.com",
                "4K Webcam", 89.00, "Delayed",
                "TRK-55112233", "2026-12-14", "2026-12-16T09:15:00Z",
            ),
        ]
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            if count == 0:
                conn.executemany(
                    """
                    INSERT INTO orders (
                        order_id, customer_name, customer_email, item_name,
                        amount_usd, status, tracking_number, estimated_delivery, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    sample_orders,
                )

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (order_id.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def list_orders_by_email(self, email: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE LOWER(customer_email) = LOWER(?) ORDER BY updated_at DESC",
                (email.strip(),),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_escalation_ticket(
        self,
        session_id: str,
        reason: str,
        order_id: Optional[str] = None,
        priority: str = "normal",
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            seq = conn.execute("SELECT COUNT(*) FROM escalation_tickets").fetchone()[0] + 1
            ticket_id = f"TKT-{1000 + seq}"
            conn.execute(
                """
                INSERT INTO escalation_tickets (ticket_id, session_id, order_id, reason, priority, status)
                VALUES (?, ?, ?, ?, ?, 'Open')
                """,
                (ticket_id, session_id, order_id, reason, priority),
            )
            row = conn.execute(
                "SELECT * FROM escalation_tickets WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            return dict(row)

    def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (session_id, role, content, tool_trace_json)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, json.dumps(tool_trace or [])),
            )

    def get_history(self, session_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, tool_trace_json, created_at
                FROM conversation_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            items = []
            for r in reversed(rows):
                items.append(
                    {
                        "role": r["role"],
                        "content": r["content"],
                        "tool_trace": json.loads(r["tool_trace_json"] or "[]"),
                        "created_at": r["created_at"],
                    }
                )
            return items
