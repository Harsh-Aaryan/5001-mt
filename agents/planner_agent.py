from __future__ import annotations

import re
from typing import Dict, List

from core.ollama_client import OllamaClient, OllamaError


class PlannerAgent:
    def __init__(self, llm: OllamaClient) -> None:
        self.llm = llm

    def run(self, query: str, reflection_feedback: str = "") -> Dict[str, List[str]]:
        feedback_line = f"Reflection feedback: {reflection_feedback}" if reflection_feedback else ""
        prompt = f"""You are the Query Planner Agent in an Agentic RAG system.
Your job is to break the user question into 2-4 focused sub-queries for retrieval.

User question: {query}
{feedback_line}

Write the sub-queries as a numbered list, one per line. Example:
1. What is retrieval-augmented generation?
2. How do agents improve RAG pipelines?

Sub-queries:"""

        try:
            raw = self.llm.generate(prompt)
            sub_queries = _parse_list(raw)
        except OllamaError:
            sub_queries = []

        if not sub_queries:
            sub_queries = _heuristic_split(query)

        return {
            "sub_queries": sub_queries[:5],
            "tool_tasks": [f"Find recent research papers about: {query}"],
            "source_priority": ["vector_db", "arxiv", "web"],
        }


def _parse_list(text: str) -> List[str]:
    items: List[str] = []
    for line in text.splitlines():
        line = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip()
        if len(line) > 10:
            items.append(line)
    return items


def _heuristic_split(query: str) -> List[str]:
    parts = [p.strip() for p in query.split(" and ") if p.strip()]
    return parts if parts else [query]
