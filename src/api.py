"""FastAPI server and interactive chat UI for the AI Customer Support Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import CustomerSupportAgent
from src.db import SupportDatabase
from src.rag import PolicyVectorStore
from src.tools import ToolRegistry

BASE_DIR = Path(__file__).resolve().parent.parent
POLICIES_DIR = BASE_DIR / "data" / "policies"


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)


def create_app(db_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="AI Customer Support Agent", version="1.0.0")
    resolved_db = db_path or os.getenv("SUPPORT_DB_PATH", str(BASE_DIR / "support_agent.db"))
    db = SupportDatabase(resolved_db)
    vector_store = PolicyVectorStore(POLICIES_DIR)
    tools = ToolRegistry(db=db, vector_store=vector_store)
    agent = CustomerSupportAgent(db=db, tools=tools)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "ai-customer-support-agent"}

    @app.post("/chat")
    def chat(req: ChatRequest):
        try:
            res = agent.handle_message(req.session_id, req.message)
            return {
                "session_id": res.session_id,
                "reply": res.reply,
                "tool_trace": res.tool_trace,
                "escalated": res.escalated,
                "mode": res.mode,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/orders/{order_id}")
    def get_order(order_id: str):
        order = db.get_order(order_id)
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")
        return {"order": order}

    @app.get("/history/{session_id}")
    def history(session_id: str):
        return {"session_id": session_id, "turns": db.get_history(session_id)}

    @app.get("/", response_class=HTMLResponse)
    def ui():
        return """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>AI Customer Support Agent</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; max-width: 780px; margin: 2rem auto; padding: 0 1rem; }
    #log { background: #1e293b; border-radius: 12px; padding: 1rem; min-height: 320px; margin-bottom: 1rem; overflow-y: auto; }
    .msg { margin: 0.75rem 0; padding: 0.6rem 0.9rem; border-radius: 8px; white-space: pre-wrap; }
    .user { background: #312e81; text-align: right; }
    .bot { background: #0f172a; border: 1px solid #334155; }
    form { display: flex; gap: 0.5rem; }
    input { flex: 1; padding: 0.7rem; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #fff; }
    button { padding: 0.7rem 1.2rem; border-radius: 8px; border: none; background: #4f46e5; color: #fff; font-weight: 600; cursor: pointer; }
  </style>
</head>
<body>
  <h2>AI Customer Support Agent (RAG + Tool Calling)</h2>
  <div id="log"></div>
  <form id="f">
    <input id="m" placeholder="Ask about returns, shipping, or order ORD-1001..." required />
    <button type="submit">Send</button>
  </form>
  <script>
    const sid = 'web-' + Math.random().toString(36).slice(2, 8);
    const log = document.getElementById('log');
    document.getElementById('f').onsubmit = async (e) => {
      e.preventDefault();
      const input = document.getElementById('m');
      const text = input.value.trim();
      if (!text) return;
      log.innerHTML += '<div class="msg user">' + text + '</div>';
      input.value = '';
      const r = await fetch('/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ session_id: sid, message: text }) });
      const d = await r.json();
      log.innerHTML += '<div class="msg bot">' + d.reply + '</div>';
    };
  </script>
</body>
</html>"""

    return app


app = create_app()
