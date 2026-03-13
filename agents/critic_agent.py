from __future__ import annotations

from typing import Dict, List

from core.ollama_client import OllamaClient, OllamaError


class CriticAgent:
    def __init__(self, llm: OllamaClient) -> None:
        self.llm = llm

    def run(
        self,
        query: str,
        draft_answer: str,
        citations: List[str],
        confidence: str,
    ) -> Dict[str, str]:
        prompt = f"""You are a critical reviewer checking if an answer is well-supported.
Question: {query}
Answer: {draft_answer[:600]}
Citations found: {', '.join(citations) if citations else 'none'}
Confidence: {confidence}

Does this answer adequately address the question with evidence?
Start your reply with APPROVE if yes, or REJECT if not, then give one sentence of feedback.
Example: APPROVE - The answer is grounded and covers the main points.
Example: REJECT - Missing explanation of how reflection loops work.

Your review:"""

        try:
            raw = self.llm.generate(prompt).strip()
        except OllamaError:
            raw = ""

        approve, feedback = _parse_review(raw, citations, confidence)
        return {"approve": "true" if approve else "false", "feedback": feedback}


def _parse_review(text: str, citations: List[str], confidence: str) -> tuple[bool, str]:
    if not text:
        approve = bool(citations) and confidence in {"medium", "high"}
        return approve, "Looks grounded." if approve else "Needs stronger evidence."

    upper = text.upper()
    approve = upper.startswith("APPROVE") or (
        "APPROVE" in upper[:30] and "REJECT" not in upper[:30]
    )
    # Extract the feedback sentence (after the first dash or newline)
    feedback = text
    for sep in (" - ", "\n", " — "):
        if sep in text:
            feedback = text.split(sep, 1)[-1].strip()
            break
    return approve, feedback[:200]
