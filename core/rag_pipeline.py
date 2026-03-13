from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

from agents.critic_agent import CriticAgent
from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.synthesis_agent import SynthesisAgent
from agents.tool_agent import ToolAgent
from core.document_loader import load_documents
from core.embeddings import EmbeddingModel
from core.ollama_client import OllamaClient
from core.vector_store import InMemoryVectorStore


@dataclass
class PipelineResult:
    query: str
    final_answer: str
    confidence: str
    citations: List[str]
    reflection_feedback: List[str]


class AgenticRAGPipeline:
    def __init__(self) -> None:
        self.llm = OllamaClient()
        self.embed_model = EmbeddingModel(self.llm)
        self.vector_store = InMemoryVectorStore(self.embed_model)

        self.planner = PlannerAgent(self.llm)
        self.retriever = RetrievalAgent(self.vector_store)
        self.tool_agent = ToolAgent()
        self.synthesizer = SynthesisAgent(self.llm)
        self.critic = CriticAgent(self.llm)

        self.max_loops = int(os.getenv("MAX_REFLECTION_LOOPS", "2"))

    def index_sources(self, paths: List[str]) -> int:
        docs = load_documents(paths)
        if not docs:
            return 0
        return self.vector_store.add_documents(docs)

    def run(self, query: str) -> PipelineResult:
        reflection_notes: List[str] = []
        feedback = ""

        final_answer = ""
        confidence = "low"
        citations: List[str] = []

        for _ in range(self.max_loops + 1):
            plan = self.planner.run(query=query, reflection_feedback=feedback)
            retrieved = self.retriever.run(sub_queries=plan["sub_queries"], top_k_per_query=3)
            tools_out = self.tool_agent.run(query=query, tool_tasks=plan["tool_tasks"])
            draft = self.synthesizer.run(
                query=query,
                retrieved_chunks=retrieved,
                tool_results=tools_out,
            )

            final_answer = draft["answer"]
            confidence = draft["confidence"]
            citations = draft["citations"]

            critique = self.critic.run(
                query=query,
                draft_answer=final_answer,
                citations=citations,
                confidence=confidence,
            )

            feedback = critique["feedback"]
            reflection_notes.append(feedback)

            if critique["approve"] == "true":
                break

        return PipelineResult(
            query=query,
            final_answer=final_answer,
            confidence=confidence,
            citations=citations,
            reflection_feedback=reflection_notes,
        )
