"""Tool-calling Customer Support Agent with RAG grounding, memory, and safe escalation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from src.db import SupportDatabase
from src.tools import ToolRegistry

SYSTEM_PROMPT = """You are a grounded AI Customer Support Agent.
Rules:
1. Always call tools (`search_company_policies`, `get_order_status`, `list_customer_orders`) before answering policy or order questions.
2. Never invent order statuses, tracking numbers, or policy terms not returned by tools.
3. If a question is outside company policies or cannot be answered from tool results, say so clearly and offer/trigger `escalate_to_human`.
4. If an order is Delayed or a customer requests a human specialist, call `escalate_to_human`.
"""

ORDER_ID_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


@dataclass
class AgentResponse:
    session_id: str
    reply: str
    tool_trace: List[Dict[str, Any]]
    escalated: bool
    mode: str  # "llm_tool_calling" | "deterministic_pipeline"


class CustomerSupportAgent:
    """Multi-turn RAG + tool-calling customer support agent."""

    def __init__(self, db: SupportDatabase, tools: ToolRegistry) -> None:
        self.db = db
        self.tools = tools

    def handle_message(self, session_id: str, user_message: str) -> AgentResponse:
        if not user_message or not user_message.strip():
            raise ValueError("user_message must be non-empty")

        history = self.db.get_history(session_id, limit=10)
        self.db.append_turn(session_id, "user", user_message.strip())

        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if openai_key:
            response = self._run_openai_tool_loop(session_id, user_message.strip(), history, openai_key)
        else:
            response = self._run_deterministic_pipeline(session_id, user_message.strip(), history)

        self.db.append_turn(session_id, "assistant", response.reply, tool_trace=response.tool_trace)
        return response

    def _run_openai_tool_loop(
        self,
        session_id: str,
        user_message: str,
        history: List[Dict[str, Any]],
        api_key: str,
        max_steps: int = 4,
    ) -> AgentResponse:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": f"[session_id={session_id}] {user_message}"})

        tool_trace: List[Dict[str, Any]] = []
        escalated = False

        with httpx.Client(timeout=30.0) as client:
            for _ in range(max_steps):
                res = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": self.tools.schemas(),
                        "tool_choice": "auto",
                        "temperature": 0.2,
                    },
                )
                res.raise_for_status()
                msg = res.json()["choices"][0]["message"]
                messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return AgentResponse(
                        session_id=session_id,
                        reply=msg.get("content") or "I could not generate a response.",
                        tool_trace=tool_trace,
                        escalated=escalated,
                        mode="llm_tool_calling",
                    )

                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    result = self.tools.execute(fn_name, args)
                    if fn_name == "escalate_to_human" and result.get("escalated"):
                        escalated = True
                    tool_trace.append({"tool": fn_name, "arguments": args, "result": result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result),
                        }
                    )

        return AgentResponse(
            session_id=session_id,
            reply="I have escalated your request to a human specialist for further review.",
            tool_trace=tool_trace,
            escalated=escalated,
            mode="llm_tool_calling",
        )

    def _extract_context_order_id(self, message: str, history: List[Dict[str, Any]]) -> Optional[str]:
        match = ORDER_ID_RE.search(message)
        if match:
            return match.group(0).upper()
        for turn in reversed(history):
            m = ORDER_ID_RE.search(turn["content"])
            if m:
                return m.group(0).upper()
        return None

    def _run_deterministic_pipeline(
        self,
        session_id: str,
        user_message: str,
        history: List[Dict[str, Any]],
    ) -> AgentResponse:
        """
        Grounded offline tool-routing pipeline when no LLM API key is configured.
        Demonstrates real RAG retrieval, SQL order lookup, context resolution, and safe escalation.
        """
        tool_trace: List[Dict[str, Any]] = []
        parts: List[str] = []
        escalated = False
        lower = user_message.lower()

        # 1. Explicit human escalation request
        if any(kw in lower for kw in ("human", "agent", "representative", "escalate", "manager")):
            order_id = self._extract_context_order_id(user_message, history)
            esc = self.tools.execute(
                "escalate_to_human",
                {"session_id": session_id, "reason": user_message, "order_id": order_id, "priority": "high"},
            )
            tool_trace.append({"tool": "escalate_to_human", "arguments": {"session_id": session_id, "order_id": order_id}, "result": esc})
            escalated = True
            ticket_id = esc["ticket"]["ticket_id"]
            parts.append(
                f"I have escalated your request to a human support specialist (Ticket **{ticket_id}**)."
            )

        # 2. Email-based order listing
        email_match = EMAIL_RE.search(user_message)
        if email_match:
            email = email_match.group(0)
            res = self.tools.execute("list_customer_orders", {"customer_email": email})
            tool_trace.append({"tool": "list_customer_orders", "arguments": {"customer_email": email}, "result": res})
            if res.get("found"):
                summary = "; ".join(
                    f"{o['order_id']} ({o['item_name']} — {o['status']})" for o in res["orders"]
                )
                parts.append(f"Orders for {email}: {summary}.")
            else:
                parts.append(f"I could not find any orders associated with {email}.")

        # 3. Order ID lookup (from current message or conversation history)
        order_id = self._extract_context_order_id(user_message, history)
        mentions_order = bool(ORDER_ID_RE.search(user_message)) or any(
            kw in lower for kw in ("order", "tracking", "status", "delivery", "package", "shipped", "delayed")
        )
        if order_id and mentions_order:
            res = self.tools.execute("get_order_status", {"order_id": order_id})
            tool_trace.append({"tool": "get_order_status", "arguments": {"order_id": order_id}, "result": res})
            if res.get("found"):
                o = res["order"]
                trk = o["tracking_number"] or "Not yet assigned"
                parts.append(
                    f"Order **{o['order_id']}** ({o['item_name']}, ${o['amount_usd']:.2f}) is currently "
                    f"**{o['status']}**. Tracking: `{trk}`. Estimated delivery: {o['estimated_delivery']}."
                )
                if o["status"].lower() == "delayed" and not escalated:
                    esc = self.tools.execute(
                        "escalate_to_human",
                        {
                            "session_id": session_id,
                            "reason": f"Order {o['order_id']} is Delayed",
                            "order_id": o["order_id"],
                            "priority": "high",
                        },
                    )
                    tool_trace.append({"tool": "escalate_to_human", "arguments": {"order_id": o["order_id"]}, "result": esc})
                    escalated = True
                    parts.append(
                        f"Because this order is delayed, I opened escalation ticket **{esc['ticket']['ticket_id']}** for carrier investigation."
                    )
            else:
                parts.append(res.get("error", f"Order {order_id} was not found."))

        # 4. Policy RAG search
        pol = self.tools.execute("search_company_policies", {"query": user_message})
        tool_trace.append({"tool": "search_company_policies", "arguments": {"query": user_message}, "result": pol})
        if pol.get("found"):
            top = pol["matches"][0]
            parts.append(f"According to **{top['source']}**: {top['content']}")

        # 5. Safe unknown-question fallback (never hallucinate)
        if not parts:
            parts.append(
                "I don't have verified information in our company policies or order records to answer that safely. "
                "Please share an Order ID (e.g., `ORD-1001`) or ask to escalate to a human specialist."
            )

        return AgentResponse(
            session_id=session_id,
            reply="\n\n".join(parts),
            tool_trace=tool_trace,
            escalated=escalated,
            mode="deterministic_pipeline",
        )
