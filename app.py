"""Interface de démonstration UniDoc (Streamlit).

Lancement : streamlit run app.py
"""
from __future__ import annotations

import html
import json

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from unidoc.config import CONFIG
from unidoc.evaluate import RESULTS_DIR
from unidoc.graphrag import graph_exists
from unidoc.ingest import index_exists

st.set_page_config(page_title="UniDoc — RAG vs GraphRAG", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")

PRIMARY, DARK, TINT, AMBER, INK, MUTED = "#0F766E", "#115E59", "#E6F4F1", "#D97706", "#1E1919", "#524A3E"
Q1 = "Quelle est la condition de rachat d'un module ?"
Q2 = "Quels sont les grands thèmes abordés dans ce corpus ?"
MODES = {"naive": "RAG naïf", "advanced": "RAG avancé", "graph": "GraphRAG"}
MODE_STYLE = {  # couleur, icône, sous-titre
    "naive": ("#78716C", "🔍", "Top-k cosinus"),
    "advanced": (PRIMARY, "⚡", "HyDE · hybride · reranking"),
    "graph": (AMBER, "🕸️", "Communautés de Leiden"),
}
PALETTE = ["#0F766E", "#D97706", "#2563EB", "#9333EA", "#DC2626", "#059669", "#CA8A04", "#DB2777", "#0891B2",
           "#4B5563"]

# ------------------------------------------------------------------ Style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput input, button {{ font-family: 'Inter', sans-serif !important; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stToolbar"], .stAppDeployButton, [data-testid="stAppDeployButton"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{ background: #FBFAF8; border-right: 1px solid #E7E2DA; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}

/* En-tête */
.hero {{ background: linear-gradient(120deg, {DARK} 0%, {PRIMARY} 55%, #14B8A6 100%); border-radius: 22px;
        padding: 26px 32px; color: #fff; display: flex; justify-content: space-between; align-items: center;
        gap: 24px; box-shadow: 0 10px 30px rgba(15,118,110,.25); margin-bottom: 18px; position: relative; overflow: hidden; }}
.hero:after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
              background: rgba(255,255,255,.07); }}
.hero h1 {{ margin: 0; font-size: 34px; font-weight: 800; color: #fff; letter-spacing: -.02em; }}
.hero p {{ margin: 4px 0 0; opacity: .9; font-size: 16px; }}
.hero .tagline {{ display: inline-block; margin-top: 10px; background: rgba(255,255,255,.16); border-radius: 99px;
                  padding: 4px 12px; font-size: 13px; font-weight: 600; }}
.kpis {{ display: flex; gap: 12px; z-index: 1; }}
.kpi {{ background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 16px;
        padding: 12px 18px; min-width: 112px; text-align: center; backdrop-filter: blur(4px); }}
.kpi b {{ display: block; font-size: 28px; font-weight: 800; line-height: 1.1; }}
.kpi span {{ font-size: 12.5px; opacity: .9; }}

/* Onglets */
.stTabs div[role="tablist"] {{ gap: 6px; background: #F7F5F2; padding: 6px; border-radius: 14px; border: 0; }}
.stTabs button[role="tab"] {{ height: 44px; border-radius: 10px; padding: 0 18px; border: 0; }}
.stTabs button[role="tab"] p {{ font-weight: 600; font-size: 15px; }}
.stTabs button[role="tab"][aria-selected="true"] {{ background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
.stTabs button[role="tab"][aria-selected="true"] p {{ color: {PRIMARY}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}

/* Boutons */
.stButton button {{ border-radius: 12px; font-weight: 600; border: 1px solid #E7E2DA; padding: .55rem 1rem; }}
.stButton button[kind="primary"] {{ background: {PRIMARY}; border-color: {PRIMARY}; }}
.stButton button[kind="primary"]:hover {{ background: {DARK}; border-color: {DARK}; }}
.stTextInput input {{ border-radius: 12px; font-size: 17px; padding: .7rem 1rem; }}

/* Cartes génériques */
.sec-title {{ font-size: 20px; font-weight: 800; color: {INK}; margin: 6px 0 2px; }}
.sec-sub {{ color: {MUTED}; font-size: 14.5px; margin-bottom: 12px; }}
.qcard {{ border-radius: 14px; padding: 12px 16px; background: {TINT}; border: 1px solid #B7E1D8; }}
.mode-head {{ display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-radius: 14px 14px 0 0;
              color: #fff; font-weight: 800; font-size: 17px; }}
.mode-head small {{ display: block; font-weight: 500; font-size: 12.5px; opacity: .9; }}
.mode-head .ic {{ font-size: 22px; }}
.mode-body {{ border: 1px solid #E7E2DA; border-top: 0; border-radius: 0 0 14px 14px; padding: 14px 16px 6px;
              background: #fff; }}
.stats {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
.chip {{ display: inline-flex; align-items: center; gap: 4px; background: #F7F5F2; border: 1px solid #E7E2DA;
         border-radius: 99px; padding: 3px 10px; font-size: 12.5px; font-weight: 600; color: {MUTED}; }}
.chip.ok {{ background: {TINT}; color: {PRIMARY}; border-color: #B7E1D8; }}
.chip.warn {{ background: #FFF7ED; color: {AMBER}; border-color: #FCD9A8; }}
.answer {{ font-size: 15.5px; line-height: 1.55; color: {INK}; }}
.chunk {{ background: #FBFAF8; border: 1px solid #E7E2DA; border-left: 4px solid {PRIMARY}; border-radius: 10px;
          padding: 9px 12px; margin: 8px 0; font-size: 13.5px; }}
.chunk .meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }}
.chunk .src {{ font-weight: 700; color: {INK}; font-size: 12.5px; }}
.chunk .score {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; color: {PRIMARY}; font-weight: 600; }}
.chunk .txt {{ color: {MUTED}; }}
.sbar {{ height: 4px; border-radius: 99px; background: #EEE9E2; margin-top: 6px; overflow: hidden; }}
.sbar i {{ display: block; height: 100%; background: {PRIMARY}; border-radius: 99px; }}

/* Pipeline avancé */
.step {{ background: #fff; border: 1px solid #E7E2DA; border-radius: 16px; padding: 14px 16px; height: 100%; }}
.step .n {{ display: inline-flex; width: 26px; height: 26px; border-radius: 50%; background: {PRIMARY}; color: #fff;
            align-items: center; justify-content: center; font-weight: 800; font-size: 13px; margin-right: 6px; }}
.step h4 {{ display: inline; font-size: 16px; font-weight: 800; }}
.step p {{ color: {MUTED}; font-size: 13.5px; margin: 6px 0 0; }}
.hyde {{ background: #FFF7ED; border: 1.5px dashed {AMBER}; border-radius: 14px; padding: 12px 14px;
         font-style: italic; font-size: 14px; color: {INK}; }}
.hyde b {{ font-style: normal; color: {AMBER}; font-size: 12px; letter-spacing: .05em; }}
.rank {{ background: #FBFAF8; border: 1px solid #E7E2DA; border-radius: 12px; padding: 10px; }}
.rank h5 {{ margin: 0 0 6px; font-size: 12px; letter-spacing: .06em; color: {MUTED}; text-transform: uppercase; }}
.rank .it {{ background: #fff; border: 1px solid #E7E2DA; border-radius: 8px; padding: 5px 8px; margin: 4px 0;
             font-size: 12.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.formula {{ font-family: 'JetBrains Mono', monospace; background: {TINT}; color: {DARK}; border-radius: 10px;
            padding: 8px 12px; font-size: 13.5px; text-align: center; margin: 10px 0; }}

/* Communautés */
.comm {{ background: #fff; border: 1px solid #E7E2DA; border-radius: 14px; padding: 12px 14px; margin-bottom: 12px;
         border-top: 4px solid var(--c); }}
.comm h4 {{ margin: 0 0 4px; font-size: 15.5px; font-weight: 800; }}
.comm p {{ color: {MUTED}; font-size: 13px; margin: 0 0 6px; }}
.comm .ents {{ font-size: 11.5px; color: #78716C; }}

/* Barre latérale */
.side-brand {{ display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 22px; margin-bottom: 2px; }}
.side-brand span {{ display: inline-flex; width: 36px; height: 36px; border-radius: 10px; background: {PRIMARY};
                    color: #fff; align-items: center; justify-content: center; font-size: 19px; }}
.side-sub {{ color: {MUTED}; font-size: 13px; margin-bottom: 14px; }}
.status {{ display: flex; align-items: center; gap: 10px; background: #fff; border: 1px solid #E7E2DA;
           border-radius: 12px; padding: 10px 12px; margin-bottom: 8px; font-size: 13.5px; }}
.status .dot {{ width: 10px; height: 10px; border-radius: 50%; flex: none; }}
.status b {{ display: block; font-size: 13.5px; }}
.status small {{ color: {MUTED}; }}
.side-h {{ font-size: 12px; font-weight: 700; letter-spacing: .08em; color: {MUTED}; text-transform: uppercase;
           margin: 18px 0 6px; }}
.empty {{ text-align: center; padding: 50px 20px; color: {MUTED}; border: 2px dashed #E7E2DA; border-radius: 18px; }}
.empty b {{ display: block; font-size: 20px; color: {INK}; margin-bottom: 6px; }}
</style>
""", unsafe_allow_html=True)


def esc(text: str) -> str:
    return html.escape(text or "")


# ------------------------------------------------------------------ Pipelines (chargés une fois)
@st.cache_resource(show_spinner="Chargement du RAG naïf…")
def naive_pipe(top_k: int):
    from unidoc.naive_rag import NaiveRAG
    return NaiveRAG(top_k=top_k)


@st.cache_resource(show_spinner="Chargement du RAG avancé (BM25 + reranker)…")
def advanced_pipe(use_hyde: bool, n_exp: int, use_bm25: bool, use_rerank: bool, top_n: int):
    from unidoc.advanced_rag import AdvancedRAG
    return AdvancedRAG(use_hyde=use_hyde, n_expansions=n_exp, use_bm25=use_bm25,
                       use_rerank=use_rerank, top_n=top_n)


@st.cache_resource(show_spinner="Chargement du graphe…")
def graph_pipe():
    from unidoc.graphrag import GraphRAG
    return GraphRAG()


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


stats = load_json(CONFIG.storage_dir / "index_stats.json") if index_exists() else None
gstats = load_json(CONFIG.graph_dir / "stats.json") if graph_exists() else None

# ------------------------------------------------------------------ Barre latérale
with st.sidebar:
    st.markdown('<div class="side-brand"><span>📚</span>UniDoc</div>'
                '<div class="side-sub">Groupe 8 · RAG avancé &amp; GraphRAG · TALN</div>', unsafe_allow_html=True)
    idx_txt = (f"<b>Index vectoriel</b><small>{stats['documents']} PDF · {stats['chunks']} chunks · {stats['strategy']}</small>"
               if stats else "<b>Index vectoriel</b><small>absent</small>")
    g_txt = (f"<b>Graphe GraphRAG</b><small>{gstats['entites']} entités · {gstats['communautes_niveau0']} communautés</small>"
             if gstats else "<b>Graphe GraphRAG</b><small>absent</small>")
    st.markdown(f'<div class="status"><div class="dot" style="background:{PRIMARY if stats else "#DC2626"}"></div><div>{idx_txt}</div></div>'
                f'<div class="status"><div class="dot" style="background:{PRIMARY if gstats else "#DC2626"}"></div><div>{g_txt}</div></div>'
                f'<div class="status"><div class="dot" style="background:{AMBER}"></div><div><b>LLM</b><small>{esc(CONFIG.llm_model)}</small></div></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="side-h">Réglages du RAG naïf</div>', unsafe_allow_html=True)
    top_k = st.slider("Top-k (passages)", 1, 10, 5)
    st.markdown('<div class="side-h">Réglages du RAG avancé</div>', unsafe_allow_html=True)
    use_hyde = st.toggle("HyDE (document hypothétique)", True)
    n_exp = st.slider("Reformulations de la requête", 0, 4, 2)
    use_bm25 = st.toggle("Recherche hybride BM25 + RRF", True)
    use_rerank = st.toggle("Reranking cross-encoder", True)
    top_n = st.slider("Passages gardés après reranking", 1, 10, 5)
    st.markdown('<div class="side-h">Réglages de GraphRAG</div>', unsafe_allow_html=True)
    graph_mode = st.segmented_control("Type de recherche", ["global", "local"], default="global",
                                      help="Globale : map-reduce sur les rapports de communautés (questions de synthèse). "
                                           "Locale : voisinage des entités de la question (questions précises).")
    graph_mode = graph_mode or "global"

    with st.expander("🛠️ Construire / reconstruire"):
        chunking = st.radio("Découpage", ["recursive", "semantic"], horizontal=True)
        if st.button("Indexer les PDF", width="stretch"):
            from unidoc.ingest import build_index
            with st.spinner("Découpage + embeddings…"):
                st.write(build_index(chunking))
            st.cache_resource.clear()
            st.rerun()
        if st.button("Construire le graphe (appels LLM)", width="stretch", disabled=not index_exists()):
            from unidoc.graphrag import build_graphrag
            bar = st.progress(0.0, text="Démarrage…")
            st.write(build_graphrag(progress=lambda m, f: bar.progress(min(f, 1.0), text=m)))
            st.cache_resource.clear()
            st.rerun()

# ------------------------------------------------------------------ En-tête
kpis = [(stats["documents"] if stats else "–", "documents PDF"), (stats["chunks"] if stats else "–", "chunks"),
        (gstats["entites"] if gstats else "–", "entités"), (gstats["communautes_niveau0"] if gstats else "–", "communautés")]
st.markdown(f"""<div class="hero"><div><h1>UniDoc</h1>
<p>L'assistant documentaire du Master IA : une question, trois façons d'y répondre.</p>
<span class="tagline">RAG naïf · RAG avancé · GraphRAG — évalués avec Ragas</span></div>
<div class="kpis">{''.join(f'<div class="kpi"><b>{v}</b><span>{l}</span></div>' for v, l in kpis)}</div></div>""",
            unsafe_allow_html=True)

if not index_exists():
    st.markdown('<div class="empty"><b>Aucun index pour l\'instant</b>Ouvrez « Construire / reconstruire » dans la '
                'barre latérale, ou lancez <code>python -m unidoc ingest</code>.</div>', unsafe_allow_html=True)
    st.stop()

tab_cmp, tab_adv, tab_graph, tab_eval = st.tabs(
    ["💬  Comparer les approches", "🔬  Pipeline avancé pas à pas", "🕸️  Graphe de connaissances", "📊  Évaluation Ragas"])


def chunk_cards(chunks, limit: int = 10, max_score: float | None = None):
    scores = [c.score for c in chunks if c.score is not None]
    top = max_score or (max(scores) if scores else 1) or 1
    out = []
    for i, c in enumerate(chunks[:limit], 1):
        text = c.text if len(c.text) < 360 else c.text[:360] + "…"
        score = f'<span class="score">{c.score:.3f}</span>' if c.score is not None else ""
        bar = (f'<div class="sbar"><i style="width:{max(4, min(100, 100 * c.score / top)):.0f}%"></i></div>'
               if c.score is not None and c.score > 0 else "")
        out.append(f'<div class="chunk"><div class="meta"><span class="src">[{i}] {esc(c.citation)}</span>{score}</div>'
                   f'<div class="txt">{esc(text)}</div>{bar}</div>')
    st.markdown("".join(out), unsafe_allow_html=True)


def short(label: str) -> str:
    """'01_Reglement_Etudes_Master_IA.pdf · chunk-0002' -> 'Reglement Etudes · #0002'."""
    name, _, cid = label.partition(" · ")
    stem = name.rsplit(".", 1)[0].split("_", 1)[-1].replace("_", " ")
    words = stem.split()
    return f"{' '.join(words[:2])} · #{cid.split('-')[-1]}" if cid else stem


def run(mode: str, question: str):
    if mode == "naive":
        return naive_pipe(top_k).query(question)
    if mode == "advanced":
        return advanced_pipe(use_hyde, n_exp, use_bm25, use_rerank, top_n).query(question)
    return graph_pipe().query(question, graph_mode)


# ------------------------------------------------------------------ Onglet 1 : comparaison
with tab_cmp:
    st.markdown('<div class="sec-title">Une question, trois approches</div>'
                '<div class="sec-sub">Choisissez une question fil rouge ou posez la vôtre, puis comparez les réponses côte à côte.</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button(f"🎯 Q1 · précise — {Q1}", width="stretch"):
        st.session_state.question = Q1
    if c2.button(f"🌐 Q2 · globale — {Q2}", width="stretch"):
        st.session_state.question = Q2
    qcol, mcol, bcol = st.columns([5, 4, 1.3], vertical_alignment="bottom")
    question = qcol.text_input("Question", key="question", placeholder="Posez une question sur le corpus…")
    available = [m for m in MODES if m != "graph" or graph_exists()]
    chosen = mcol.pills("Approches", available, selection_mode="multi", default=available,
                        format_func=lambda m: f"{MODE_STYLE[m][1]} {MODES[m]}") or []
    go_btn = bcol.button("Lancer ▶", type="primary", disabled=not question or not chosen, width="stretch")

    if go_btn:
        st.session_state.results = {}
        for m in chosen:
            with st.spinner(f"{MODES[m]} en cours…"):
                try:
                    st.session_state.results[m] = run(m, question)
                except Exception as exc:  # on affiche l'erreur sans arrêter la démo
                    st.session_state.results[m] = exc

    results = st.session_state.get("results", {})
    if not results:
        st.markdown('<div class="empty"><b>Prêt</b>Cliquez sur Q1 ou Q2, puis sur « Lancer ».</div>',
                    unsafe_allow_html=True)
    else:
        cols = st.columns(len(results), gap="medium")
        for col, (m, res) in zip(cols, results.items()):
            color, icon, sub = MODE_STYLE[m]
            with col:
                label = MODES[m] + (f" · {graph_mode}" if m == "graph" else "")
                st.markdown(f'<div class="mode-head" style="background:{color}"><span class="ic">{icon}</span>'
                            f'<div>{label}<small>{sub}</small></div></div>', unsafe_allow_html=True)
                with st.container(border=False):
                    if isinstance(res, Exception):
                        st.error(f"{type(res).__name__} : {res}")
                        continue
                    sources = {c.source for c in res.contexts}
                    st.markdown(f'<div class="mode-body"><div class="stats">'
                                f'<span class="chip">⏱ {res.seconds} s</span>'
                                f'<span class="chip ok">📄 {len(res.contexts)} contextes</span>'
                                f'<span class="chip">🗂️ {len(sources)} sources</span></div></div>',
                                unsafe_allow_html=True)
                    with st.container(border=True):
                        st.markdown(res.answer)
                    with st.expander("Contextes transmis au LLM"):
                        chunk_cards(res.contexts)

# ------------------------------------------------------------------ Onglet 2 : pas à pas
with tab_adv:
    st.markdown('<div class="sec-title">Le RAG avancé, étape par étape</div>'
                '<div class="sec-sub">Avant la recherche (expansion, HyDE) → pendant (dense + BM25, RRF) → après (reranking).</div>',
                unsafe_allow_html=True)
    res = st.session_state.get("results", {}).get("advanced")
    if res is None or isinstance(res, Exception):
        st.markdown('<div class="empty"><b>Aucune exécution du RAG avancé</b>Lancez une question avec « RAG avancé » '
                    'dans l\'onglet de comparaison.</div>', unsafe_allow_html=True)
    else:
        t = res.trace
        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            refs = "".join(f"<p>• {esc(v)}</p>" for v in t["reformulations"]) or "<p>(désactivé)</p>"
            st.markdown(f'<div class="step"><span class="n">1</span><h4>Expansion de requête</h4>{refs}</div>',
                        unsafe_allow_html=True)
        with s2:
            hy = esc(t["hyde"][:420]) + ("…" if len(t["hyde"]) > 420 else "") if t["hyde"] else "(désactivé)"
            st.markdown(f'<div class="step"><span class="n">2</span><h4>HyDE</h4>'
                        f'<div class="hyde" style="margin-top:8px"><b>DOCUMENT HYPOTHÉTIQUE · peut être faux</b><br>{hy}</div></div>',
                        unsafe_allow_html=True)
        with s3:
            st.markdown(f'<div class="step"><span class="n">3</span><h4>Recherche hybride</h4>'
                        f'<p>{len(t["classements"])} listes classées (dense et BM25, pour chaque formulation), '
                        f'fusionnées en <b>{t["n_candidats"]} candidats</b> distincts.</p></div>', unsafe_allow_html=True)

        st.markdown('<div class="sec-title" style="margin-top:18px">Classements avant fusion</div>', unsafe_allow_html=True)
        lists = t["classements"]
        rcols = st.columns(min(4, len(lists)) or 1)
        for i, (name, ids) in enumerate(lists.items()):
            kind, _, label = name.partition(":")
            items = "".join(f'<div class="it" title="{esc(x)}">{j}. {esc(short(x))}</div>' for j, x in enumerate(ids[:5], 1))
            with rcols[i % len(rcols)]:
                st.markdown(f'<div class="rank" style="margin-bottom:10px"><h5>{"🧭 Dense" if kind == "dense" else "🔤 BM25"} · '
                            f'{esc(label)}</h5>{items}</div>', unsafe_allow_html=True)
        st.markdown('<div class="formula">RRF(d) = Σ<sub>listes</sub> 1 / (60 + rang(d))</div>', unsafe_allow_html=True)

        f1, f2 = st.columns(2, gap="medium")
        with f1:
            st.markdown('<div class="sec-title">4 · Fusion RRF (top 10)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Chunk": short(r["chunk"]), "Score RRF": r["score_rrf"]} for r in t["rrf_top"]]),
                         width="stretch", hide_index=True)
        with f2:
            st.markdown('<div class="sec-title">5 · Reranking cross-encoder</div>', unsafe_allow_html=True)
            rr = pd.DataFrame(t["rerank"])
            fig = go.Figure(go.Bar(x=rr["score"], y=[short(c) for c in rr["chunk"]], orientation="h",
                                   marker_color=[PRIMARY if s == rr["score"].max() else "#C9C2B8" for s in rr["score"]],
                                   text=rr["score"].round(2), textposition="outside",
                                   hovertext=rr["chunk"], hoverinfo="text+x"))
            fig.update_layout(height=260, margin=dict(l=0, r=30, t=10, b=10), plot_bgcolor="white",
                              yaxis=dict(autorange="reversed"), xaxis=dict(gridcolor="#EEE9E2", zerolinecolor="#A8A29E"),
                              font=dict(family="Inter"))
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Onglet 3 : graphe
with tab_graph:
    st.markdown('<div class="sec-title">Graphe de connaissances & communautés de Leiden</div>'
                '<div class="sec-sub">Chaque couleur est une communauté (un thème) ; la taille d\'un nœud reflète son nombre de relations.</div>',
                unsafe_allow_html=True)
    if not graph_exists():
        st.markdown('<div class="empty"><b>Graphe absent</b>Construisez-le depuis la barre latérale ou avec '
                    '<code>python -m unidoc graph</code>.</div>', unsafe_allow_html=True)
    else:
        g, reports = graph_pipe().g, graph_pipe().reports
        level0 = sorted([r for r in reports if r["level"] == 0], key=lambda r: len(r["nodes"]), reverse=True)
        color_of = {n: PALETTE[i % len(PALETTE)] for i, r in enumerate(level0) for n in r["nodes"]}
        gcol, ccol = st.columns([3, 2], gap="medium")
        with gcol:
            min_deg = st.slider("Masquer les entités de degré inférieur à", 0, 5, 2)
            sub = g.subgraph([n for n in g.nodes if g.degree(n) >= min_deg])
            pos = nx.spring_layout(sub, seed=7, k=0.55)
            ex, ey = [], []
            for a, b in sub.edges:
                ex += [pos[a][0], pos[b][0], None]
                ey += [pos[a][1], pos[b][1], None]
            nodes = list(sub.nodes)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#E2DDD5", width=1), hoverinfo="none"))
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                text=[n.title() if sub.degree(n) >= 4 else "" for n in nodes], textposition="top center",
                textfont=dict(size=10, color=INK),
                marker=dict(size=[9 + 3 * sub.degree(n) for n in nodes], color=[color_of.get(n, "#C9C2B8") for n in nodes],
                            line=dict(color="white", width=1.5), opacity=.95),
                hovertext=[f"<b>{n}</b><br>{g.nodes[n]['description'][:180]}" for n in nodes], hoverinfo="text"))
            fig.update_layout(height=600, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                              xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="#FBFAF8",
                              paper_bgcolor="#FBFAF8", font=dict(family="Inter"))
            st.plotly_chart(fig, width="stretch")
        with ccol:
            st.markdown(f'<div class="sec-sub">{len(level0)} communautés de niveau 0 · les plus grandes :</div>',
                        unsafe_allow_html=True)
            cards = []
            for i, r in enumerate(level0[:8]):
                subs = [s["title"] for s in reports if s.get("parent") == r["id"]]
                imp = r.get("importance", "?")
                cards.append(f'<div class="comm" style="--c:{PALETTE[i % len(PALETTE)]}"><h4>{esc(str(r["title"]))}</h4>'
                             f'<p>{esc(str(r.get("summary", ""))[:200])}</p>'
                             f'<div class="stats"><span class="chip">{len(r["nodes"])} entités</span>'
                             f'<span class="chip ok">importance {imp}</span>'
                             + (f'<span class="chip">{len(subs)} sous-communautés</span>' if subs else "")
                             + f'</div><div class="ents">{esc(", ".join(r["nodes"][:10]))}</div></div>')
            st.markdown("".join(cards), unsafe_allow_html=True)

# ------------------------------------------------------------------ Onglet 4 : Ragas
with tab_eval:
    st.markdown('<div class="sec-title">Évaluation Ragas</div>'
                '<div class="sec-sub">Un LLM juge note chaque réponse : les scores servent à comparer les approches.</div>',
                unsafe_allow_html=True)
    summary = load_json(RESULTS_DIR / "summary.json")
    if not summary:
        st.markdown('<div class="empty"><b>Aucun résultat</b>Lancez <code>python -m unidoc eval --subset</code> '
                    '(plusieurs minutes, nombreux appels LLM).</div>', unsafe_allow_html=True)
    else:
        metrics = ["Faithfulness", "Answer Relevance", "Context Precision"]
        desc = {"Faithfulness": "affirmations appuyées par le contexte",
                "Answer Relevance": "la réponse traite la question",
                "Context Precision": "passages utiles classés en tête"}
        base = summary.get("RAG naïf", {}).get("global", {})
        best = summary.get("RAG avancé", {}).get("global", {})
        mcols = st.columns(3)
        for col, m in zip(mcols, metrics):
            v, b0 = best.get(m), base.get(m)
            with col.container(border=True):
                st.metric(f"{m} · RAG avancé", f"{v:.2f}" if v is not None else "–",
                          delta=f"{v - b0:+.2f} vs naïf" if v is not None and b0 is not None else None)
                st.caption(desc[m])
        colors = {"RAG naïf": "#A8A29E", "RAG avancé": PRIMARY, "GraphRAG": AMBER}
        fig = go.Figure()
        for mode, e in summary.items():
            vals = [e["global"].get(m) for m in metrics]
            fig.add_trace(go.Bar(name=mode, x=metrics, y=vals, marker_color=colors.get(mode, "#888"),
                                 text=[f"{v:.2f}" if v is not None else "" for v in vals], textposition="outside"))
        fig.update_layout(barmode="group", height=400, yaxis=dict(range=[0, 1.1], gridcolor="#EEE9E2"),
                          plot_bgcolor="white", margin=dict(t=20, l=0, r=0, b=0), bargap=.25,
                          legend=dict(orientation="h", y=1.08, x=0), font=dict(family="Inter", size=14))
        g1, g2 = st.columns([3, 2], gap="medium")
        with g1:
            st.plotly_chart(fig, width="stretch")
        with g2:
            st.markdown('<div class="sec-title" style="font-size:16px">Temps moyen par question</div>',
                        unsafe_allow_html=True)
            st.markdown("".join(f'<div class="status"><div class="dot" style="background:{colors.get(m, "#888")}"></div>'
                                f'<div><b>{m}</b><small>{e["secondes_moyennes"]} s</small></div></div>'
                                for m, e in summary.items()), unsafe_allow_html=True)
            st.markdown('<div class="sec-title" style="font-size:16px;margin-top:12px">Par type de question</div>',
                        unsafe_allow_html=True)
            detail = [{"Approche": mode, "Métrique": m, **{k: (round(v, 2) if v == v else None) for k, v in val.items()}}
                      for mode, e in summary.items() for m, val in e["par_type"].items()]
            st.dataframe(pd.DataFrame(detail), width="stretch", hide_index=True, height=250)
        for f in sorted(RESULTS_DIR.glob("*.csv")):
            if f.stem.endswith("_reponses"):
                continue
            with st.expander(f"Détail par question : {f.stem}"):
                st.dataframe(pd.read_csv(f), width="stretch")
