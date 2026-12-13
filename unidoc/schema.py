"""Structures de données communes aux trois pipelines."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    """Un passage transmis au LLM, avec sa provenance et son score."""
    text: str
    source: str = ""
    page: str = ""
    score: float | None = None
    chunk_id: str = ""

    @property
    def citation(self) -> str:
        return f"{self.source} p.{self.page}" if self.page else self.source


@dataclass
class RAGResult:
    mode: str
    question: str
    answer: str
    contexts: list[Chunk]
    seconds: float = 0.0
    trace: dict = field(default_factory=dict)  # étapes intermédiaires, affichées dans l'interface

    def to_dict(self) -> dict:
        return asdict(self)
