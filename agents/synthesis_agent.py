from __future__ import annotations

import re
from typing import Dict, List

from core.ollama_client import OllamaClient, OllamaError


class SynthesisAgent:
    def __init__(self, llm: OllamaClient) -> None:
        self.llm = llm

    def run(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, str]],
        tool_results: Dict[str, List[Dict[str, str]]],
    ) -> Dict[str, str]:
        context_sections = []

        for idx, chunk in enumerate(retrieved_chunks, start=1):
            # Limit each chunk to 400 chars to keep the prompt within model token limits
            excerpt = chunk["text"][:400].strip()
            context_sections.append(
                f"[R{idx}] (source: {chunk['source']}, score: {chunk.get('score', 'n/a')})\n{excerpt}"
            )

        for tool_name, results in tool_results.items():
            for idx, item in enumerate(results, start=1):
                body = item.get("summary") or item.get("snippet") or ""
                if body:
                    context_sections.append(
                        f"[{tool_name.upper()}{idx}] {item.get('title', '')}\n{body}"
                    )

        context = "\n\n".join(context_sections) if context_sections else "No evidence available."

        prompt = f"""You are a research assistant. Answer the question below using ONLY the numbered evidence passages.
Cite the passage tags like [R1] or [ARXIV1] inline when you use them.
If the evidence does not support a claim, say so honestly.

Question: {query}

Evidence:
{context}

Answer:"""

        try:
            answer = self.llm.generate(prompt)
        except OllamaError:
            answer = ""

        if not answer or len(answer.strip()) < 20:
            # Hard fallback: stitch the top passage excerpts
            snippets = [
                f"[R{i}] {chunk['text'][:200].strip()}"
                for i, chunk in enumerate(retrieved_chunks[:3], start=1)
            ]
            answer = (
                "Based on the retrieved passages: " + " | ".join(snippets)
                if snippets
                else "Could not generate an answer from the available evidence."
            )

        citations = _extract_citations(answer, retrieved_chunks, tool_results)
        confidence = _score_confidence(answer, citations)

        return {"answer": answer.strip(), "citations": citations, "confidence": confidence}


def _extract_citations(
    text: str,
    chunks: List[Dict[str, str]],
    tool_results: Dict[str, List[Dict[str, str]]],
) -> List[str]:
    found = re.findall(r"\[(R\d+|ARXIV\d+|WEB\d+)\]", text, re.IGNORECASE)
    if found:
        return list(dict.fromkeys(t.upper() for t in found))
    # Auto-assign if model forgot to cite
    auto: List[str] = [f"R{i}" for i in range(1, min(len(chunks), 3) + 1)]
    if tool_results.get("arxiv"):
        auto.append("ARXIV1")
    return auto


def _score_confidence(answer: str, citations: List[str]) -> str:
    if not citations or len(answer) < 80:
        return "low"
    if len(citations) >= 2 and len(answer) > 200:
        return "high"
    return "medium"
