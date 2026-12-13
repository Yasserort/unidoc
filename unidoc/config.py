"""Configuration centrale du projet (lue depuis le fichier .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# Sous Windows, le Bloc-notes enregistre souvent ".env" sous le nom ".env.txt" : on accepte les deux.
for _name in (".env", ".env.txt"):
    if (ROOT / _name).exists():
        load_dotenv(ROOT / _name)
        break


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Config:
    # --- LLM (toute API compatible OpenAI : Groq, OpenAI, Ollama, LM Studio...) ---
    llm_api_base: str = field(default_factory=lambda: _env("LLM_API_BASE", "https://api.groq.com/openai/v1"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "llama-3.3-70b-versatile"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.1")))
    llm_context_window: int = field(default_factory=lambda: int(_env("LLM_CONTEXT_WINDOW", "32000")))
    # Effort de raisonnement des modèles gpt-oss (low / medium / high) : low économise le quota
    reasoning_effort: str = field(default_factory=lambda: _env("LLM_REASONING_EFFORT", "low"))
    # Modèle juge pour Ragas (par défaut le même que LLM_MODEL) : un autre modèle = un autre quota
    judge_model: str = field(default_factory=lambda: _env("RAGAS_JUDGE_MODEL", ""))
    # Pause minimale entre deux appels au LLM (utile avec les quotas des API gratuites).
    llm_min_interval: float = field(default_factory=lambda: float(_env("LLM_MIN_INTERVAL", "0")))

    # --- Modèles locaux (téléchargés depuis Hugging Face au premier lancement) ---
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small"))
    rerank_model: str = field(default_factory=lambda: _env(
        "RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"))

    # --- Découpage ---
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "256")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "40")))

    # --- Chemins ---
    corpus_dir: Path = ROOT / "data" / "corpus"
    storage_dir: Path = ROOT / "storage"

    @property
    def chroma_dir(self) -> Path:
        return self.storage_dir / "chroma"

    @property
    def nodes_path(self) -> Path:
        return self.storage_dir / "nodes.json"

    @property
    def graph_dir(self) -> Path:
        return self.storage_dir / "graphrag"

    @property
    def uses_e5(self) -> bool:
        return "e5" in self.embed_model.lower()


CONFIG = Config()
