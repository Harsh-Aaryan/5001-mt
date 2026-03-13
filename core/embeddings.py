from __future__ import annotations

from typing import List

from core.ollama_client import OllamaClient


class EmbeddingModel:
    def __init__(self, ollama: OllamaClient) -> None:
        self.ollama = ollama

    def encode(self, text: str) -> List[float]:
        return self.ollama.embed(text)
