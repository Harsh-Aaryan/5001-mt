from __future__ import annotations

from typing import Dict, List

from tools.arxiv_client import search_arxiv
from tools.web_search_client import search_web


class ToolAgent:
    def run(self, query: str, tool_tasks: List[str]) -> Dict[str, List[Dict[str, str]]]:
        text = " ".join([query] + tool_tasks).lower()
        use_arxiv = any(k in text for k in ["paper", "arxiv", "research", "survey"])
        use_web = any(k in text for k in ["latest", "recent", "news", "current", "trend"])

        # For research workloads, keep arXiv enabled by default.
        if not use_arxiv:
            use_arxiv = True

        arxiv_results = search_arxiv(query, max_results=3) if use_arxiv else []
        web_results = search_web(query, max_results=3) if use_web else []

        return {"arxiv": arxiv_results, "web": web_results}
