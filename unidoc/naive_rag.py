"""RAG naïf : embedding de la question -> top-k cosinus -> LLM."""
from __future__ import annotations

import time

from . import prompts
from .ingest import load_index, node_to_chunk
from .models import complete
from .schema import Chunk, RAGResult


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] (source : {c.citation})\n{c.text}" for i, c in enumerate(chunks, 1))


class NaiveRAG:
    name = "RAG naïf"

    def __init__(self, top_k: int = 5):
        self.index, _ = load_index()
        self.top_k = top_k

    def retrieve(self, question: str) -> list[Chunk]:
        retriever = self.index.as_retriever(similarity_top_k=self.top_k)
        return [node_to_chunk(n.node, n.score) for n in retriever.retrieve(question)]

    def query(self, question: str) -> RAGResult:
        t0 = time.time()
        chunks = self.retrieve(question)
        answer = complete(prompts.ANSWER.format(context=format_context(chunks), question=question))
        return RAGResult(self.name, question, answer, chunks, round(time.time() - t0, 2))
