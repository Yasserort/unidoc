"""Modèles simulés pour tester tout le code sans clé API ni téléchargement de modèle.

- FakeLLM renvoie des réponses plausibles selon le type de prompt (JSON pour GraphRAG, texte sinon).
- HashEmbedding produit des vecteurs « sac de mots » hachés : des textes qui partagent des mots sont proches.
- OverlapReranker classe les passages par mots communs avec la question.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, List, Optional

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

WORD = re.compile(r"[a-zàâçéèêëîïôûùüÿœ']{4,}", re.I)


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


class FakeLLM(CustomLLM):
    calls: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="fake", context_window=32000, num_output=512)

    def _respond(self, prompt: str) -> str:
        if "graphe de connaissances à partir d'un texte" in prompt:
            text = prompt.split("Texte :")[-1]
            cands = list(dict.fromkeys(w.upper() for w in words(text) if len(w) > 7))[:6]
            ents = [{"name": c, "type": "CONCEPT", "description": f"{c.lower()} est mentionné dans le cours."}
                    for c in cands]
            rels = [{"source": a, "target": b, "description": f"{a} est lié à {b}", "strength": 5}
                    for a, b in zip(cands, cands[1:])]
            claims = [{"subject": cands[0], "claim": text.strip()[:80]}] if cands else []
            return "Voici le JSON :\n```json\n" + json.dumps(
                {"entities": ents, "relations": rels, "claims": claims}, ensure_ascii=False) + "\n```"
        if "rapport d'une communauté" in prompt:
            first = re.search(r"- ([A-ZÀ-Ÿ' ]+) \(", prompt)
            title = first.group(1).title() if first else "Thème"
            return json.dumps({"title": title, "summary": f"Ce thème porte sur {title}.", "importance": 6,
                               "findings": [f"{title} est central.", "Relations nombreuses."]}, ensure_ascii=False)
        if "note d'utilité" in prompt:
            theme = re.search(r"Thème : (.+)", prompt)
            return json.dumps({"points": [{"description": f"Le corpus traite de {theme.group(1) if theme else '?'}",
                                           "score": 70}]}, ensure_ascii=False)
        if "Fusionne ces descriptions" in prompt:
            return "Description fusionnée de l'entité."
        if "reformulations" in prompt:
            return "1. Conditions pour racheter un module\n2. Règle de rachat d'une matière non validée"
        if "Écris un court passage" in prompt:
            return ("Article — Rachat d'un module. Le jury peut racheter un module lorsque la note du module "
                    "et la moyenne générale du semestre atteignent un seuil.")
        return "Réponse simulée fondée sur les extraits [1]."

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        self.calls += 1
        return CompletionResponse(text=self._respond(prompt))

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        yield self.complete(prompt)


class HashEmbedding(BaseEmbedding):
    dim: int = 512

    def _vec(self, text: str) -> List[float]:
        v = np.zeros(self.dim)
        for w in words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v + 1e-6).tolist()

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._vec(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._vec(text)


class OverlapReranker(BaseNodePostprocessor):
    top_n: int = 5

    def _postprocess_nodes(self, nodes: List[NodeWithScore],
                           query_bundle: Optional[QueryBundle] = None) -> List[NodeWithScore]:
        q = set(words(query_bundle.query_str))
        for n in nodes:
            n.score = len(q & set(words(n.node.get_content()))) / (len(q) or 1)
        return sorted(nodes, key=lambda n: n.score, reverse=True)[: self.top_n]


def install() -> FakeLLM:
    from unidoc.models import set_models

    llm = FakeLLM()
    set_models(llm=llm, embed_model=HashEmbedding(), reranker=OverlapReranker())
    return llm
