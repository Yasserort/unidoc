"""Création des modèles : LLM, modèle d'embedding et reranker.

Les objets sont créés une seule fois puis réutilisés (cache).
"""
from __future__ import annotations

import time
from functools import lru_cache

from llama_index.core import Settings
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM

from .config import CONFIG

_overrides: dict = {}


def set_models(llm: LLM | None = None, embed_model: BaseEmbedding | None = None, reranker=None) -> None:
    """Remplace les modèles (utilisé par les tests avec des modèles simulés)."""
    _overrides.update({k: v for k, v in
                       {"llm": llm, "embed": embed_model, "reranker": reranker}.items() if v is not None})
    get_llm.cache_clear()
    get_embed_model.cache_clear()
    get_reranker.cache_clear()


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    if "llm" in _overrides:
        return _overrides["llm"]
    if not CONFIG.llm_api_key:
        raise RuntimeError(
            "Aucune clé API LLM : copiez .env.example vers .env et renseignez LLM_API_KEY "
            "(ou mettez LLM_API_KEY=ollama pour un modèle local Ollama)."
        )
    from llama_index.llms.openai_like import OpenAILike

    extra = {}
    if "gpt-oss" in CONFIG.llm_model and CONFIG.reasoning_effort:
        # Moins de « réflexion » = beaucoup moins de tokens consommés (quota Groq)
        extra["reasoning_effort"] = CONFIG.reasoning_effort
    llm = OpenAILike(
        model=CONFIG.llm_model,
        additional_kwargs=extra,
        api_base=CONFIG.llm_api_base,
        api_key=CONFIG.llm_api_key,
        temperature=CONFIG.llm_temperature,
        context_window=CONFIG.llm_context_window,
        is_chat_model=True,
        max_retries=6,
        timeout=120,
    )
    Settings.llm = llm
    return llm


@lru_cache(maxsize=1)
def get_embed_model() -> BaseEmbedding:
    if "embed" in _overrides:
        embed = _overrides["embed"]
    else:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        kwargs = {}
        if CONFIG.uses_e5:  # les modèles E5 attendent ces préfixes
            kwargs = {"query_instruction": "query: ", "text_instruction": "passage: "}
        embed = HuggingFaceEmbedding(model_name=CONFIG.embed_model, **kwargs)
    Settings.embed_model = embed
    return embed


@lru_cache(maxsize=1)
def get_reranker():
    """Cross-encoder multilingue (lit la question et le passage ensemble)."""
    if "reranker" in _overrides:
        return _overrides["reranker"]
    from llama_index.core.postprocessor import SentenceTransformerRerank

    return SentenceTransformerRerank(model=CONFIG.rerank_model, top_n=5)


_last_call = [0.0]


def _retry_delay(exc: Exception) -> float | None:
    """Durée d'attente conseillée par l'API en cas de limite de débit (erreur 429), sinon None."""
    import re
    text = str(exc)
    if "429" not in text and "rate limit" not in text.lower():
        return None
    if "tokens per day" in text or "requests per day" in text:
        raise RuntimeError("Quota JOURNALIER de l'API atteint : changez LLM_MODEL dans .env ou réessayez plus tard.\n" + text[:300])
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    return (int(m.group(1) or 0) * 60 + float(m.group(2)) + 1) if m else 10.0


def complete(prompt: str, max_attempts: int = 12) -> str:
    """Appel simple au LLM. En cas de limite de débit par minute, attend le délai demandé puis réessaie."""
    for attempt in range(1, max_attempts + 1):
        if CONFIG.llm_min_interval > 0:
            wait = CONFIG.llm_min_interval - (time.time() - _last_call[0])
            if wait > 0:
                time.sleep(wait)
        _last_call[0] = time.time()
        try:
            return get_llm().complete(prompt).text.strip()
        except Exception as exc:
            delay = _retry_delay(exc)
            if delay is None or attempt == max_attempts:
                raise
            time.sleep(min(delay, 70))
    raise RuntimeError("unreachable")
