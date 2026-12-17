# AI Customer Support Agent (RAG + Tool Calling)

An agentic Python customer support system combining **Retrieval-Augmented Generation (RAG)** over company policies, **SQLite order & ticket tables**, **structured tool calling**, **multi-turn conversation memory**, and **safe escalation**.

- **Live Deployment (Render Free Tier)**: https://ai-customer-support-agent-mmlu.onrender.com
- **Health Check**: https://ai-customer-support-agent-mmlu.onrender.com/health
- **GitHub Repository**: https://github.com/Praveenkumar0065/ai-customer-support-agent

## Architecture
- **Policy RAG Vector Store (`src/rag.py`)**: Indexes markdown policy files (`returns.md`, `shipping.md`, `warranty.md`) with TF-IDF cosine similarity and a relevance threshold (`min_score=0.12`) to prevent hallucinating answers to out-of-scope queries.
- **SQLite Persistence (`src/db.py`)**: Stores `orders`, `escalation_tickets`, and `conversation_turns` across sessions.
- **Tool Registry (`src/tools.py`)**: Exposes OpenAI-compatible tool schemas (`search_company_policies`, `get_order_status`, `list_customer_orders`, `escalate_to_human`).
- **Agent Orchestrator (`src/agent.py`)**: Runs a multi-step LLM tool-calling loop when `OPENAI_API_KEY` is configured, and falls back to a grounded deterministic tool-routing pipeline offline.
- **FastAPI + Web UI (`src/api.py`)**: Exposes `/chat`, `/orders/{order_id}`, `/history/{session_id}`, `/health`, and an interactive browser chat UI at `/`.

## Setup & Running Locally
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run tests
pytest -v

# Start API & Chat UI
uvicorn src.api:app --reload --port 8000
```

## Known Limitations
- Live LLM tool-calling requires `OPENAI_API_KEY` in `.env`. Without an API key, the agent runs its deterministic tool-routing pipeline so all RAG, SQL order lookup, memory, and escalation flows remain functional and testable offline.
