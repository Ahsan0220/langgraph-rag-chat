# LangGraph RAG Chat

A Streamlit chat app that answers questions with a **LangGraph** tool-calling agent. The agent retrieves from a local FAISS knowledge base (RAG) and can also run simple math tools.

Built for recruiters and reviewers: clone, add API keys, run one command.

## What it demonstrates

- **RAG**: text docs → chunks → Gemini embeddings → FAISS → `search_docs` tool
- **Agent loop**: LangGraph (`llm_call` ⇄ `tool_node`) with Groq
- **UI**: Streamlit chat with history, tool traces, and a clear-chat control

```
User question
    → Groq LLM (tool-calling)
        → search_docs (FAISS) and/or add / multiply / divide
    → final answer in Streamlit chat
```

## Quick start

1. Copy `.env.example` to `.env` and add:
   - `GROQ_API_KEY` from [Groq](https://console.groq.com)
   - `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) (embeddings)
2. Install and run:

```bash
uv sync
uv run python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

Try: `What is RAG?` or `What is 12 times 8?`

## Project layout

| Path | Role |
|------|------|
| `app.py` | Streamlit chat UI |
| `src/rag/agent.py` | Tools, FAISS, LangGraph agent |
| `sample_docs/` | Knowledge-base `.txt` files |
| `experiment.ipynb` | Notebook version of the same pipeline |

## Stack

Python 3.12 · LangGraph · LangChain · FAISS · Groq · Google Generative AI embeddings · Streamlit · uv
