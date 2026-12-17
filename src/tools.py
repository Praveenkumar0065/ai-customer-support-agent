"""Structured tool-calling registry and execution handlers for the Support Agent."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from src.db import SupportDatabase
from src.rag import PolicyVectorStore


class ToolRegistry:
    """Exposes OpenAI/Gemini-compatible tool schemas and executes tool calls safely."""

    def __init__(self, db: SupportDatabase, vector_store: PolicyVectorStore) -> None:
        self.db = db
        self.vector_store = vector_store
        self._handlers: Dict[str, Callable[..., Dict[str, Any]]] = {
            "search_company_policies": self._search_company_policies,
            "get_order_status": self._get_order_status,
            "list_customer_orders": self._list_customer_orders,
            "escalate_to_human": self._escalate_to_human,
        }

    def schemas(self) -> List[Dict[str, Any]]:
        """Return OpenAI function-calling tool specifications."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_company_policies",
                    "description": "Search official company return, refund, shipping, and warranty policies.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Policy question or keywords"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_order_status",
                    "description": "Retrieve real-time order status, tracking number, and delivery estimate by Order ID (e.g. ORD-1001).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string", "description": "Order ID such as ORD-1001"},
                        },
                        "required": ["order_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_customer_orders",
                    "description": "List all orders belonging to a customer email address.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customer_email": {"type": "string", "description": "Customer email address"},
                        },
                        "required": ["customer_email"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "escalate_to_human",
                    "description": "Escalate unresolved, high-risk, delayed, or out-of-scope issues to a human support specialist.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "session_id": {"type": "string"},
                            "reason": {"type": "string"},
                            "order_id": {"type": "string"},
                            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                        },
                        "required": ["session_id", "reason"],
                    },
                },
            },
        ]

    def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        handler = self._handlers.get(name)
        if not handler:
            return {"error": f"Unknown tool: {name}"}
        try:
            return handler(**arguments)
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}

    def _search_company_policies(self, query: str) -> Dict[str, Any]:
        matches = self.vector_store.search(query, top_k=3)
        return {
            "found": len(matches) > 0,
            "matches": [
                {"source": m.source, "content": m.content, "score": m.score} for m in matches
            ],
        }

    def _get_order_status(self, order_id: str) -> Dict[str, Any]:
        order = self.db.get_order(order_id)
        if not order:
            return {"found": False, "error": f"No order found with ID '{order_id}'."}
        return {"found": True, "order": order}

    def _list_customer_orders(self, customer_email: str) -> Dict[str, Any]:
        orders = self.db.list_orders_by_email(customer_email)
        return {"found": len(orders) > 0, "orders": orders}

    def _escalate_to_human(
        self,
        session_id: str,
        reason: str,
        order_id: Optional[str] = None,
        priority: str = "normal",
    ) -> Dict[str, Any]:
        ticket = self.db.create_escalation_ticket(
            session_id=session_id,
            reason=reason,
            order_id=order_id,
            priority=priority,
        )
        return {"escalated": True, "ticket": ticket}
