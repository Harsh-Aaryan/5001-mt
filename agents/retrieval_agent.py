from __future__ import annotations

from typing import Dict, List

from core.vector_store import InMemoryVectorStore


class RetrievalAgent:
    def __init__(self, vector_store: InMemoryVectorStore) -> None:
        self.vector_store = vector_store

    def run(self, sub_queries: List[str], top_k_per_query: int = 3) -> List[Dict[str, str]]:
        gathered: List[Dict[str, str]] = []
        seen = set()

        for sq in sub_queries:
            results = self.vector_store.search(sq, top_k=top_k_per_query)
            for item in results:
                key = (item["source"], item["text"][:80])
                if key in seen:
                    continue
                seen.add(key)
                gathered.append(item)

        return gathered
