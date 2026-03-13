from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from core.embeddings import EmbeddingModel


@dataclass
class VectorRecord:
    chunk_id: str
    source: str
    text: str
    vector: np.ndarray


class InMemoryVectorStore:
    def __init__(self, embeddings: EmbeddingModel) -> None:
        self.embeddings = embeddings
        self.records: List[VectorRecord] = []
        self._next_id = 0

    def add_documents(self, docs: List[Dict[str, str]]) -> int:
        """Embed and store docs, skipping any chunk whose embedding fails. Returns count added."""
        added = 0
        for doc in docs:
            try:
                vector = np.array(self.embeddings.encode(doc["text"]), dtype=np.float32)
            except Exception:
                continue  # skip chunks that fail to embed
            self.records.append(
                VectorRecord(
                    chunk_id=f"chunk-{self._next_id}",
                    source=doc["source"],
                    text=doc["text"],
                    vector=vector,
                )
            )
            self._next_id += 1
            added += 1
        return added

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, str]]:
        if not self.records:
            return []

        q = np.array(self.embeddings.encode(query), dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []

        scored = []
        for record in self.records:
            denom = np.linalg.norm(record.vector) * q_norm
            score = float(np.dot(record.vector, q) / denom) if denom else 0.0
            scored.append((score, record))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, record in scored[:top_k]:
            results.append(
                {
                    "chunk_id": record.chunk_id,
                    "source": record.source,
                    "text": record.text,
                    "score": f"{score:.4f}",
                }
            )
        return results
