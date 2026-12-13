"""Test de bout en bout avec modèles simulés : python -m pytest tests -q (ou python tests/test_pipeline.py)."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from unidoc.config import CONFIG  # noqa: E402

Q1 = "Quelle est la condition de rachat d'un module ?"
Q2 = "Quels sont les grands thèmes abordés dans ce corpus ?"


def setup_module(_=None):
    import fake_models
    # Stockage temporaire pour ne pas écraser le vrai index
    CONFIG.storage_dir = Path(__file__).resolve().parent / "_storage_test"
    shutil.rmtree(CONFIG.storage_dir, ignore_errors=True)
    fake_models.install()


def test_rrf():
    from unidoc.advanced_rag import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion({"dense": ["a", "b", "c"], "bm25": ["c", "a", "d"]}, k=60)
    assert fused[0][0] == "a"  # 1/61 + 1/62 : bien classé dans les deux listes
    assert abs(fused[0][1] - (1 / 61 + 1 / 62)) < 1e-12


def test_ingest_and_naive():
    from unidoc.ingest import build_index
    from unidoc.naive_rag import NaiveRAG
    stats = build_index()
    assert stats["documents"] == 8 and stats["chunks"] > 10
    res = NaiveRAG().query(Q1)
    assert len(res.contexts) == 5 and res.answer


def test_advanced():
    from unidoc.advanced_rag import AdvancedRAG
    res = AdvancedRAG().query(Q1)
    assert len(res.contexts) == 5
    assert res.trace["hyde"] and len(res.trace["reformulations"]) == 2
    assert any(k.startswith("bm25") for k in res.trace["classements"])
    assert "Reglement" in res.contexts[0].source  # le règlement doit sortir en tête


def test_graphrag():
    from unidoc.graphrag import GraphRAG, build_graphrag
    stats = build_graphrag(progress=lambda m, f: None)
    assert stats["entites"] > 10 and stats["communautes_niveau0"] >= 2
    g = GraphRAG()
    glob = g.query(Q2, "global")
    assert glob.contexts and glob.trace["points_retenus"]
    loc = g.query(Q1, "local")
    assert loc.contexts and loc.trace["entites"]


def test_summary_and_plot():
    from unidoc.evaluate import plot, summarize
    df = pd.DataFrame({"faithfulness": [0.8, 0.6], "answer_relevancy": [0.9, 0.7],
                       "llm_context_precision_with_reference": [1.0, 0.5], "type": ["précise", "globale"],
                       "seconds": [1.0, 2.0]})
    s = summarize({"naive": df, "advanced": df})
    assert s["RAG naïf"]["global"]["Faithfulness"] == 0.7
    out = CONFIG.storage_dir / "plot.png"
    plot(s, out)
    assert out.stat().st_size > 1000


if __name__ == "__main__":
    setup_module()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"✓ {name}")
