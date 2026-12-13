"""Recherche GraphRAG.

- Recherche GLOBALE (questions de synthèse) : map-reduce sur les rapports de communautés.
- Recherche LOCALE (questions sur des entités précises) : voisinage des entités dans le graphe
  + rapports de leurs communautés + chunks sources.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import prompts
from ..ingest import load_index, node_to_chunk
from ..models import complete, get_embed_model
from ..schema import Chunk, RAGResult
from .build import load_graph, parse_json


def _report_text(r: dict) -> str:
    findings = "\n".join(f"- {f}" for f in r.get("findings", []))
    return f"Thème : {r['title']}\n{r['summary']}\n{findings}"


class GraphRAG:
    name = "GraphRAG"

    def __init__(self, level: int = 0, map_top: int = 12, local_entities: int = 6,
                 min_entities: int = 4, max_reports: int = 30, workers: int | None = None):
        self.g, self.reports = load_graph()
        _, nodes = load_index()
        self.by_id = {n.node_id: n for n in nodes}
        self.level, self.map_top, self.local_entities = level, map_top, local_entities
        # Recherche globale : on ignore les très petites communautés (2-3 entités) et on limite
        # le nombre de rapports interrogés ; les appels MAP partent en parallèle.
        self.min_entities, self.max_reports = min_entities, max_reports
        # Appels MAP en parallèle (3 par défaut : compatible avec 8 000 tokens/minute du palier gratuit Groq)
        self.workers = workers or int(os.getenv("GRAPHRAG_WORKERS", "3"))
        self._entity_names = list(self.g.nodes)
        self._entity_vecs = None

    # ------------------------------------------------------------ Globale
    def global_search(self, question: str) -> RAGResult:
        t0 = time.time()
        reports = [r for r in self.reports if r["level"] == self.level] or self.reports
        big = [r for r in reports if len(r["nodes"]) >= self.min_entities]
        reports = big if len(big) >= 3 else reports
        # Priorité aux communautés importantes et grandes
        reports = sorted(reports, key=lambda r: (r.get("importance", 0), len(r["nodes"])),
                         reverse=True)[: self.max_reports]

        def map_one(r: dict) -> list[dict]:  # MAP : chaque rapport répond séparément, avec une note d'utilité
            data = parse_json(complete(prompts.GLOBAL_MAP.format(report=_report_text(r), question=question)))
            found = []
            for p in data.get("points", []):
                try:
                    score = float(p.get("score", 0))
                except (TypeError, ValueError):
                    score = 0.0
                if score > 0 and p.get("description"):
                    found.append({"theme": r["title"], "community": r["id"], "score": score,
                                  "description": str(p["description"])})
            return found

        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            points = [p for found in pool.map(map_one, reports) for p in found]
        points.sort(key=lambda p: p["score"], reverse=True)
        kept = points[: self.map_top]
        # REDUCE : on fusionne les meilleurs points en une réponse unique
        listing = "\n".join(f"[{p['theme']}] (utilité {p['score']:.0f}) {p['description']}" for p in kept)
        answer = complete(prompts.GLOBAL_REDUCE.format(points=listing or "(aucun élément utile)",
                                                       question=question))
        used = {p["community"] for p in kept}
        contexts = [Chunk(text=_report_text(r), source=f"Communauté {r['id']}", page="",
                          chunk_id=r["id"]) for r in reports if r["id"] in used]
        trace = {"type": "globale (map-reduce)", "rapports_interroges": len(reports),
                 "points_map": len(points), "points_retenus": kept}
        return RAGResult(f"{self.name} (global)", question, answer, contexts, round(time.time() - t0, 2), trace)

    # ------------------------------------------------------------ Locale
    def _match_entities(self, question: str) -> list[str]:
        embed = get_embed_model()
        if self._entity_vecs is None:
            texts = [f"{n} : {self.g.nodes[n]['description']}" for n in self._entity_names]
            self._entity_vecs = np.array(embed.get_text_embedding_batch(texts))
            self._entity_vecs /= np.linalg.norm(self._entity_vecs, axis=1, keepdims=True) + 1e-9
        q = np.array(embed.get_query_embedding(question))
        q /= np.linalg.norm(q) + 1e-9
        best = np.argsort(-self._entity_vecs @ q)[: self.local_entities]
        return [self._entity_names[i] for i in best]

    def local_search(self, question: str) -> RAGResult:
        t0 = time.time()
        entities = self._match_entities(question)
        lines = ["ENTITÉS :"] + [f"- {e} : {self.g.nodes[e]['description']}" for e in entities]
        lines.append("RELATIONS :")
        for e in entities:
            for nb in sorted(self.g.neighbors(e), key=lambda n: self.g.edges[e, n].get("weight", 0),
                             reverse=True)[:4]:
                lines.append(f"- {e} — {nb} : {self.g.edges[e, nb]['description']}")
        comm_ids = {c for e in entities for c in self.g.nodes[e].get("communities", [])}
        reports = [r for r in self.reports if r["id"] in comm_ids][:3]
        lines.append("RAPPORTS DE THÈME :")
        lines += [_report_text(r) for r in reports]
        # Chunks sources : ceux qui mentionnent le plus d'entités retenues
        counts: dict[str, int] = {}
        for e in entities:
            for s in self.g.nodes[e]["sources"]:
                counts[s] = counts.get(s, 0) + 1
        top_chunks = [node_to_chunk(self.by_id[s], counts[s]) for s in
                      sorted(counts, key=counts.get, reverse=True)[:4] if s in self.by_id]
        lines.append("EXTRAITS SOURCES :")
        lines += [f"[{i}] (source : {c.citation})\n{c.text}" for i, c in enumerate(top_chunks, 1)]
        answer = complete(prompts.LOCAL.format(context="\n".join(lines), question=question))
        contexts = top_chunks + [Chunk(text=_report_text(r), source=f"Communauté {r['id']}", chunk_id=r["id"])
                                 for r in reports]
        trace = {"type": "locale", "entites": entities, "communautes": sorted(comm_ids)}
        return RAGResult(f"{self.name} (local)", question, answer, contexts, round(time.time() - t0, 2), trace)

    def query(self, question: str, mode: str = "global") -> RAGResult:
        return self.global_search(question) if mode == "global" else self.local_search(question)
