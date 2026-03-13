# Agentic Research RAG (Ollama)

Multi-agent Retrieval-Augmented Generation system inspired by the Agentic RAG survey (Section 4.2 style architecture).

## What is implemented

- Query Planner Agent
- Retrieval Agent
- Tool Agent (ArXiv + web)
- Synthesis Agent
- Critic/Reflection Agent
- Iterative reflection loop
- Ollama execution via local server or cloud endpoint

## Project structure

- agents/
  - planner_agent.py
  - retrieval_agent.py
  - tool_agent.py
  - synthesis_agent.py
  - critic_agent.py
- core/
  - rag_pipeline.py
  - vector_store.py
  - embeddings.py
  - ollama_client.py
  - document_loader.py
- tools/
  - arxiv_client.py
  - web_search_client.py
- configs/
  - model_config.yaml
  - retrieval_config.yaml
- main.py
- requirements.txt

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Choose model backend:

Local Ollama server:

```bash
ollama serve
```

Then pull models (examples):

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

Cloud Ollama endpoint:

- Set `OLLAMA_BASE_URL` to your cloud endpoint.
- Set `OLLAMA_API_KEY` if your provider requires it.
- Set `OLLAMA_USE_OPENAI_COMPAT=true` if your endpoint uses OpenAI-compatible routes (`/v1/chat/completions`, `/v1/embeddings`).
- Skip `ollama pull` for cloud-managed models.

4. Configure environment variables (optional):

- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_CHAT_MODEL` (default: `llama3.1:8b`)
- `OLLAMA_EMBED_MODEL` (default: `nomic-embed-text`)
- `OLLAMA_API_KEY` (default: empty)
- `OLLAMA_USE_OPENAI_COMPAT` (default: `false`)
- `MAX_REFLECTION_LOOPS` (default: `2`)

## Run

Index the local workspace docs and ask a query:

```bash
python main.py --auto-index-workspace --query "How do reflection loops improve factuality in Agentic RAG?"
```

Or provide specific files:

```bash
python main.py --docs "2501.09136v1.pdf" "ins.json" --query "Design an agentic RAG architecture for research QA"
```

## Example output schema

```json
{
  "indexed_chunks": 18,
  "query": "How do reflection loops improve factuality in Agentic RAG?",
  "answer": "...",
  "confidence": "medium",
  "citations": ["R1", "ARXIV1"],
  "reflection_feedback": [
    "Need more support for claim 2",
    "Looks grounded"
  ]
}
```

## Notes

- The implementation is intentionally lightweight and local-first.
- You can replace the in-memory vector store with FAISS/Pinecone later.
- Tool-agent web search uses DuckDuckGo instant API for zero-key setup.
