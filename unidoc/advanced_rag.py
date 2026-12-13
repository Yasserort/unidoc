"""RAG avancé : expansion de requête + HyDE -> recherche hybride (dense + BM25) -> RRF -> reranking cross-encoder.

Chaque étape est enregistrée dans `trace` pour être montrée pendant la démonstration.
"""
from __future__ import annotations

import time
from collections import defaultdict

from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.retrievers.bm25 import BM25Retriever

from . import prompts
from .ingest import load_index, node_to_chunk
from .models import complete, get_reranker
from .naive_rag import format_context
from .schema import RAGResult


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float]]:
    """RRF (Cormack et al., 2009) : score(d) = somme sur les listes de 1 / (k + rang(d)).

    `rankings` associe un nom de liste à une liste d'identifiants triés du meilleur au moins bon.
    Seuls les rangs comptent : pas besoin de normaliser des scores d'échelles différentes.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranked_ids in rankings.values():
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class AdvancedRAG:
    name = "RAG avancé"

    def __init__(self, use_hyde: bool = True, n_expansions: int = 2, use_bm25: bool = True,
                 use_rerank: bool = True, candidates_k: int = 20, fused_k: int = 20, top_n: int = 5,
                 rrf_k: int = 60):
        self.index, self.nodes = load_index()
        self.by_id = {n.node_id: n for n in self.nodes}
        self.use_hyde, self.n_expansions, self.use_bm25, self.use_rerank = use_hyde, n_expansions, use_bm25, use_rerank
        self.candidates_k, self.fused_k, self.top_n, self.rrf_k = candidates_k, fused_k, top_n, rrf_k
        self.dense = self.index.as_retriever(similarity_top_k=candidates_k)
        self.bm25 = BM25Retriever.from_defaults(nodes=self.nodes, similarity_top_k=candidates_k,
                                                language="french") if use_bm25 else None

    # ---------- 1. Avant la recherche ----------
    def expand(self, question: str) -> list[str]:
        if self.n_expansions <= 0:
            return []
        raw = complete(prompts.EXPANSION.format(n=self.n_expansions, question=question))
        lines = [l.strip(" -•*0123456789.)\t") for l in raw.splitlines()]
        return [l for l in lines if len(l) > 5][: self.n_expansions]

    def hyde(self, question: str) -> str:
        return complete(prompts.HYDE.format(question=question)) if self.use_hyde else ""

    # ---------- 2. Pendant la recherche ----------
    def _ids(self, results: list[NodeWithScore]) -> list[str]:
        return [r.node.node_id for r in results]

    def search(self, question: str, variants: list[str], hyde_doc: str) -> tuple[dict, dict]:
        rankings, raw_scores = {}, {}
        dense_queries = {"dense:question": question}
        dense_queries.update({f"dense:reformulation {i}": v for i, v in enumerate(variants, 1)})
        if hyde_doc:
            dense_queries["dense:HyDE"] = hyde_doc
        for name, q in dense_queries.items():
            res = self.dense.retrieve(QueryBundle(query_str=q))
            rankings[name] = self._ids(res)
            raw_scores[name] = {r.node.node_id: r.score for r in res}
        if self.bm25 is not None:
            for name, q in {"bm25:question": question,
                            **{f"bm25:reformulation {i}": v for i, v in enumerate(variants, 1)}}.items():
                res = self.bm25.retrieve(q)
                rankings[name] = self._ids(res)
                raw_scores[name] = {r.node.node_id: r.score for r in res}
        return rankings, raw_scores

    # ---------- 3. Après la recherche ----------
    def rerank(self, question: str, fused: list[tuple[str, float]]) -> list[NodeWithScore]:
        candidates = [NodeWithScore(node=self.by_id[i], score=s) for i, s in fused[: self.fused_k]]
        if not self.use_rerank:
            return candidates[: self.top_n]
        reranker = get_reranker()
        reranker.top_n = self.top_n
        return reranker.postprocess_nodes(candidates, query_bundle=QueryBundle(question))

    def query(self, question: str) -> RAGResult:
        t0 = time.time()
        variants = self.expand(question)
        hyde_doc = self.hyde(question)
        rankings, raw_scores = self.search(question, variants, hyde_doc)
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        final = self.rerank(question, fused)
        chunks = [node_to_chunk(n.node, n.score) for n in final]
        answer = complete(prompts.ANSWER.format(context=format_context(chunks), question=question))

        label = lambda i: f"{self.by_id[i].metadata.get('file_name', '')} · {i}"
        trace = {
            "reformulations": variants,
            "hyde": hyde_doc,
            "classements": {name: [label(i) for i in ids[:5]] for name, ids in rankings.items()},
            "rrf_top": [{"chunk": label(i), "score_rrf": round(s, 4)} for i, s in fused[:10]],
            "rerank": [{"chunk": label(n.node.node_id), "score": round(float(n.score or 0), 3)} for n in final],
            "n_candidats": len(fused),
        }
        return RAGResult(self.name, question, answer, chunks, round(time.time() - t0, 2), trace)
