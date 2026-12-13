"""Interface en ligne de commande.

    python -m unidoc ingest [--chunking recursive|semantic]
    python -m unidoc graph
    python -m unidoc ask "Votre question" [--mode naive|advanced|graph-global|graph-local|all]
    python -m unidoc eval [--modes naive advanced graphrag] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap


def _print_result(res) -> None:
    print(f"\n{'=' * 80}\n{res.mode}  ({res.seconds} s)\n{'=' * 80}")
    print(textwrap.fill(res.answer, 100, replace_whitespace=False))
    print("\nContextes utilisés :")
    for i, c in enumerate(res.contexts, 1):
        score = f" — score {c.score:.3f}" if c.score is not None else ""
        print(f"  [{i}] {c.citation}{score}")
    if res.trace:
        print("\nÉtapes :", json.dumps(res.trace, ensure_ascii=False, indent=1)[:1500])


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="unidoc", description="Démo RAG naïf / RAG avancé / GraphRAG")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest", help="Indexer les PDF de data/corpus")
    s.add_argument("--chunking", choices=["recursive", "semantic"], default="recursive")
    sub.add_parser("graph", help="Construire le graphe GraphRAG (appels LLM, mis en cache)")
    s = sub.add_parser("ask", help="Poser une question")
    s.add_argument("question")
    s.add_argument("--mode", default="all", choices=["naive", "advanced", "graph-global", "graph-local", "all"])
    s = sub.add_parser("eval", help="Évaluer les pipelines avec Ragas")
    s.add_argument("--modes", nargs="+", default=None, choices=["naive", "advanced", "graphrag"])
    s.add_argument("--limit", type=int, default=None, help="N premières questions seulement")
    s.add_argument("--subset", action="store_true", help="5 questions représentatives (économise le quota)")
    args = p.parse_args(argv)

    if args.cmd == "ingest":
        from .ingest import build_index
        print(build_index(args.chunking))
    elif args.cmd == "graph":
        from .graphrag import build_graphrag
        print(build_graphrag())
    elif args.cmd == "ask":
        modes = ["naive", "advanced", "graph-global"] if args.mode == "all" else [args.mode]
        for m in modes:
            if m == "naive":
                from .naive_rag import NaiveRAG
                _print_result(NaiveRAG().query(args.question))
            elif m == "advanced":
                from .advanced_rag import AdvancedRAG
                _print_result(AdvancedRAG().query(args.question))
            else:
                from .graphrag import GraphRAG
                _print_result(GraphRAG().query(args.question, "global" if m == "graph-global" else "local"))
    elif args.cmd == "eval":
        from .evaluate import run_evaluation
        print(json.dumps(run_evaluation(args.modes, args.limit, args.subset), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
