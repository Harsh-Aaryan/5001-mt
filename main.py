from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)

from core.ollama_client import OllamaError
from core.rag_pipeline import AgenticRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic Research RAG (Ollama)")
    parser.add_argument("--query", required=True, help="Research question to answer")
    parser.add_argument(
        "--docs",
        nargs="*",
        default=[],
        help="Files to index first (.pdf, .txt, .md, .json).",
    )
    parser.add_argument(
        "--auto-index-workspace",
        action="store_true",
        help="Automatically index local .pdf/.md/.txt/.json files in current folder.",
    )
    return parser.parse_args()


def discover_workspace_docs() -> List[str]:
    """Index lightweight text files only. PDFs must be passed explicitly via --docs."""
    paths: List[str] = []
    for ext in ("*.md", "*.txt", "*.json"):
        for p in Path(".").glob(ext):
            if p.name.startswith(".") or p.name == "requirements.txt":
                continue
            paths.append(str(p))
    return paths


def main() -> None:
    args = parse_args()
    pipeline = AgenticRAGPipeline()

    docs = list(args.docs)
    if args.auto_index_workspace:
        docs.extend(discover_workspace_docs())

    # Deduplicate while preserving order.
    seen = set()
    docs = [d for d in docs if not (d in seen or seen.add(d))]

    try:
        indexed_count = pipeline.index_sources(docs) if docs else 0
        result = pipeline.run(args.query)
        output = {
            "indexed_chunks": indexed_count,
            "query": result.query,
            "answer": result.final_answer,
            "confidence": result.confidence,
            "citations": result.citations,
            "reflection_feedback": result.reflection_feedback,
        }
    except OllamaError as exc:
        output = {
            "error": str(exc),
            "hint": "Run 'ollama serve' and ensure the selected models are installed.",
        }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
