"""Indexation GraphRAG (d'après Edge et al., 2024, Microsoft Research).

1. Extraction par LLM des entités, relations et affirmations de chaque chunk
2. Fusion en un graphe de connaissances (une entité = un nœud, même si elle apparaît dans 10 chunks)
3. Détection hiérarchique de communautés avec l'algorithme de Leiden
4. Rédaction par le LLM d'un rapport (titre, résumé, constats) pour chaque communauté

Les extractions et les rapports sont mis en cache : relancer la commande reprend là où elle s'était arrêtée.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Callable

import igraph as ig
import leidenalg
import networkx as nx

from .. import prompts
from ..config import CONFIG
from ..ingest import load_index
from ..models import complete

Progress = Callable[[str, float], None]


def _noop(msg: str, frac: float) -> None:
    print(f"[{frac:5.0%}] {msg}")


def parse_json(text: str) -> dict:
    """Extrait le premier objet JSON d'une réponse de LLM (qui ajoute parfois du texte autour)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return {}
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            try:
                return json.loads(text[start:i + 1])
            except json.JSONDecodeError:
                return {}
    return {}


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip().upper()


def _load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _save(path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 1. Extraction
def extract_all(nodes, progress: Progress = _noop) -> dict:
    cache_path = CONFIG.graph_dir / "extractions.json"
    cache = _load(cache_path, {})
    for i, node in enumerate(nodes):
        if node.node_id in cache:
            continue
        progress(f"Extraction des entités : chunk {i + 1}/{len(nodes)}", 0.6 * i / len(nodes))
        data = parse_json(complete(prompts.EXTRACT.format(text=node.get_content())))
        cache[node.node_id] = {"entities": data.get("entities", []), "relations": data.get("relations", []),
                               "claims": data.get("claims", [])}
        _save(cache_path, cache)  # sauvegarde à chaque chunk : on peut interrompre sans tout perdre
    return cache


# ------------------------------------------------------------------ 2. Graphe
def build_graph(extractions: dict, summarize: bool = True, progress: Progress = _noop) -> nx.Graph:
    descriptions, types, sources = defaultdict(list), {}, defaultdict(set)
    edges = defaultdict(lambda: {"descriptions": [], "weight": 0.0, "sources": set()})
    claims = defaultdict(list)

    for chunk_id, ex in extractions.items():
        for e in ex["entities"]:
            if not isinstance(e, dict) or not e.get("name"):
                continue
            name = _norm(e["name"])
            if e.get("description"):
                descriptions[name].append(str(e["description"]))
            types.setdefault(name, str(e.get("type", "CONCEPT")))
            sources[name].add(chunk_id)
        for r in ex["relations"]:
            if not isinstance(r, dict) or not r.get("source") or not r.get("target"):
                continue
            a, b = _norm(r["source"]), _norm(r["target"])
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            edges[key]["descriptions"].append(str(r.get("description", "")))
            try:
                edges[key]["weight"] += float(r.get("strength", 1))
            except (TypeError, ValueError):
                edges[key]["weight"] += 1.0
            edges[key]["sources"].add(chunk_id)
            for n in key:
                types.setdefault(n, "CONCEPT")
                sources[n].add(chunk_id)
        for c in ex["claims"]:
            if isinstance(c, dict) and c.get("subject") and c.get("claim"):
                claims[_norm(c["subject"])].append({"claim": str(c["claim"]), "source": chunk_id})

    g = nx.Graph()
    cache_path = CONFIG.graph_dir / "entity_summaries.json"
    summaries = _load(cache_path, {})
    names = list(types)
    for i, name in enumerate(names):
        descs = list(dict.fromkeys(descriptions[name]))  # dédoublonnage en gardant l'ordre
        if summarize and len(descs) > 2:
            if name not in summaries:
                progress(f"Résumé de l'entité {name}", 0.6 + 0.1 * i / max(1, len(names)))
                summaries[name] = complete(prompts.SUMMARIZE_ENTITY.format(
                    name=name, descriptions="\n".join(f"- {d}" for d in descs)))
                _save(cache_path, summaries)
            desc = summaries[name]
        else:
            desc = " ".join(descs)
        g.add_node(name, type=types[name], description=desc, sources=sorted(sources[name]),
                   claims=claims.get(name, []))
    for (a, b), e in edges.items():
        g.add_edge(a, b, weight=e["weight"], description=" ".join(dict.fromkeys(e["descriptions"])),
                   sources=sorted(e["sources"]))
    return g


# ------------------------------------------------------------------ 3. Communautés (Leiden)
def _leiden(g: nx.Graph, seed: int = 42) -> list[list[str]]:
    if g.number_of_edges() == 0:
        return [[n] for n in g.nodes]
    names = list(g.nodes)
    idx = {n: i for i, n in enumerate(names)}
    ig_graph = ig.Graph(n=len(names), edges=[(idx[a], idx[b]) for a, b in g.edges])
    weights = [g.edges[a, b].get("weight", 1.0) for a, b in g.edges]
    part = leidenalg.find_partition(ig_graph, leidenalg.ModularityVertexPartition,
                                    weights=weights, seed=seed)
    return [[names[i] for i in comm] for comm in part]


def detect_communities(g: nx.Graph, max_size: int = 12, min_size: int = 2) -> list[dict]:
    """Leiden hiérarchique : niveau 0 sur tout le graphe, puis niveau 1 dans les grandes communautés."""
    communities = []
    level0 = [c for c in _leiden(g) if len(c) >= min_size]
    for c in sorted(level0, key=len, reverse=True):
        cid = f"C0-{len(communities)}"
        communities.append({"id": cid, "level": 0, "parent": None, "nodes": sorted(c)})
        if len(c) > max_size:
            for sub in sorted(_leiden(g.subgraph(c).copy()), key=len, reverse=True):
                if len(sub) >= min_size and len(sub) < len(c):
                    communities.append({"id": f"C1-{len(communities)}", "level": 1, "parent": cid,
                                        "nodes": sorted(sub)})
    return communities


# ------------------------------------------------------------------ 4. Rapports
def community_context(g: nx.Graph, nodes: list[str], max_chars: int = 6000) -> str:
    lines = ["ENTITÉS :"]
    ranked = sorted(nodes, key=lambda n: g.degree(n), reverse=True)
    for n in ranked:
        lines.append(f"- {n} ({g.nodes[n]['type']}) : {g.nodes[n]['description']}")
    lines.append("RELATIONS :")
    sub = g.subgraph(nodes)
    for a, b, d in sorted(sub.edges(data=True), key=lambda e: e[2].get("weight", 0), reverse=True):
        lines.append(f"- {a} — {b} : {d['description']}")
    lines.append("AFFIRMATIONS :")
    for n in ranked:
        for c in g.nodes[n]["claims"][:3]:
            lines.append(f"- {n} : {c['claim']}")
    return "\n".join(lines)[:max_chars]


def write_reports(g: nx.Graph, communities: list[dict], progress: Progress = _noop) -> list[dict]:
    cache_path = CONFIG.graph_dir / "reports.json"
    cache = {r["id"]: r for r in _load(cache_path, [])}
    reports = []
    for i, c in enumerate(communities):
        key_ok = c["id"] in cache and cache[c["id"]].get("nodes") == c["nodes"]
        if not key_ok:
            progress(f"Rapport de la communauté {c['id']} ({len(c['nodes'])} entités)",
                     0.7 + 0.3 * i / max(1, len(communities)))
            data = parse_json(complete(prompts.COMMUNITY_REPORT.format(context=community_context(g, c["nodes"]))))
            try:
                importance = float(data.get("importance", 5))
            except (TypeError, ValueError):
                importance = 5.0
            cache[c["id"]] = {**c, "title": data.get("title", c["id"]), "summary": data.get("summary", ""),
                              "importance": importance, "findings": data.get("findings", [])}
            _save(cache_path, list(cache.values()))
        reports.append(cache[c["id"]])
    _save(cache_path, reports)
    return reports


# ------------------------------------------------------------------ Orchestration
def build_graphrag(progress: Progress = _noop, summarize_entities: bool = True) -> dict:
    CONFIG.graph_dir.mkdir(parents=True, exist_ok=True)
    _, nodes = load_index()
    extractions = extract_all(nodes, progress)
    g = build_graph(extractions, summarize_entities, progress)
    # Leiden peut donner des communautés légèrement différentes d'une exécution à l'autre :
    # on réutilise celles déjà calculées si le graphe n'a pas changé, pour ne pas régénérer
    # (et repayer en tokens) tous les rapports.
    comm_path = CONFIG.graph_dir / "communities.json"
    saved = _load(comm_path, {})
    if saved.get("nodes") == sorted(g.nodes) and saved.get("communities"):
        communities = saved["communities"]
    else:
        communities = detect_communities(g)
        _save(comm_path, {"nodes": sorted(g.nodes), "communities": communities})
    for c in communities:
        for n in c["nodes"]:
            g.nodes[n].setdefault("communities", []).append(c["id"])
    _save(CONFIG.graph_dir / "graph.json", nx.node_link_data(g, edges="links"))
    reports = write_reports(g, communities, progress)
    progress("GraphRAG prêt", 1.0)
    stats = {"entites": g.number_of_nodes(), "relations": g.number_of_edges(),
             "communautes_niveau0": sum(c["level"] == 0 for c in communities),
             "communautes_niveau1": sum(c["level"] == 1 for c in communities), "chunks": len(nodes)}
    _save(CONFIG.graph_dir / "stats.json", stats)
    return stats


def graph_exists() -> bool:
    return (CONFIG.graph_dir / "graph.json").exists() and (CONFIG.graph_dir / "stats.json").exists()


def load_graph() -> tuple[nx.Graph, list[dict]]:
    if not graph_exists():
        raise FileNotFoundError("Graphe absent : lancez d'abord `python -m unidoc graph`.")
    g = nx.node_link_graph(_load(CONFIG.graph_dir / "graph.json", {}), edges="links")
    reports = _load(CONFIG.graph_dir / "reports.json", [])
    return g, reports
