"""Évaluation des trois pipelines avec Ragas (Es et al., 2023).

Métriques :
- Faithfulness      : part des affirmations de la réponse appuyées par le contexte récupéré
- Answer Relevance  : la réponse traite-t-elle la question ? (ResponseRelevancy dans Ragas)
- Context Precision : les passages utiles sont-ils classés en tête ? (avec réponse de référence)

Résultats écrits dans eval/results/ : un CSV par pipeline, summary.json et un graphique PNG.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from .config import CONFIG, ROOT

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # pas de télémétrie

EVAL_DIR = ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"
METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevance",
    "llm_context_precision_with_reference": "Context Precision",
}
MODES = ["naive", "advanced", "graphrag"]
MODE_LABELS = {"naive": "RAG naïf", "advanced": "RAG avancé", "graphrag": "GraphRAG"}


def load_questions() -> list[dict]:
    return json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))


def make_pipeline(mode: str):
    if mode == "naive":
        from .naive_rag import NaiveRAG
        return NaiveRAG()
    if mode == "advanced":
        from .advanced_rag import AdvancedRAG
        return AdvancedRAG()
    from .graphrag import GraphRAG
    return GraphRAG()


def run_pipeline(mode: str, questions: list[dict]) -> list[dict]:
    pipe = make_pipeline(mode)
    rows = []
    for i, q in enumerate(questions, 1):
        print(f"  [{MODE_LABELS[mode]}] question {i}/{len(questions)} : {q['question'][:60]}")
        if mode == "graphrag":  # recherche globale pour les questions de synthèse, locale sinon
            res = pipe.query(q["question"], mode="global" if q["type"] == "globale" else "local")
        else:
            res = pipe.query(q["question"])
        rows.append({"user_input": q["question"], "response": res.answer,
                     # 5 contextes maximum : chaque contexte coûte un appel au juge (Context Precision)
                     "retrieved_contexts": [c.text for c in res.contexts][:5] or [""],
                     "reference": q["reference"], "type": q["type"], "seconds": res.seconds})
    return rows


def ragas_scores(rows: list[dict]) -> pd.DataFrame:
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy

    from .models import get_embed_model

    judge_model = CONFIG.judge_model or CONFIG.llm_model
    extra = {}
    if "qwen" in judge_model:
        extra["reasoning_format"] = "hidden"      # pas de <think> dans la réponse (JSON lisible par Ragas)
    elif "gpt-oss" in judge_model:
        extra["reasoning_effort"] = CONFIG.reasoning_effort or "low"
    print(f"  Juge Ragas : {judge_model}")
    judge = LangchainLLMWrapper(ChatOpenAI(model=judge_model, base_url=CONFIG.llm_api_base,
                                           api_key=CONFIG.llm_api_key, temperature=0, max_retries=8,
                                           extra_body=extra or None))
    dataset = EvaluationDataset.from_list(
        [{k: r[k] for k in ("user_input", "response", "retrieved_contexts", "reference")} for r in rows])
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference()],
        llm=judge,
        embeddings=LlamaIndexEmbeddingsWrapper(get_embed_model()),
        run_config=RunConfig(max_workers=2, max_retries=8, max_wait=60, timeout=240),
    )
    df = result.to_pandas()
    for col in ("type", "seconds"):
        df[col] = [r[col] for r in rows]
    return df


def summarize(frames: dict[str, pd.DataFrame]) -> dict:
    summary = {}
    for mode, df in frames.items():
        entry = {"global": {}, "par_type": {}, "secondes_moyennes": round(float(df["seconds"].mean()), 2)}
        for col, label in METRIC_LABELS.items():
            if col in df:
                entry["global"][label] = round(float(df[col].mean(skipna=True)), 3)
                entry["par_type"][label] = {t: round(float(v), 3) for t, v in
                                            df.groupby("type")[col].mean().items()}
        summary[MODE_LABELS[mode]] = entry
    return summary


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = list(METRIC_LABELS.values())
    modes = list(summary)
    colors = ["#9CA3AF", "#0F766E", "#D97706"]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        vals = [summary[mode]["global"].get(m, 0) for m in metrics]
        bars = ax.bar([x + i * width for x in range(len(metrics))], vals, width, label=mode,
                      color=colors[i % len(colors)])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks([x + width * (len(modes) - 1) / 2 for x in range(len(metrics))], metrics)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score Ragas (0–1)")
    ax.set_title("Évaluation Ragas — UniDoc")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(modes), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Sous-ensemble représentatif (3 questions précises + 2 globales) pour économiser le quota de l'API
SUBSET = [0, 1, 3, 6, 7]


def run_evaluation(modes: list[str] | None = None, limit: int | None = None, subset: bool = False) -> dict:
    modes = modes or MODES
    questions = load_questions()
    if subset:
        questions = [questions[i] for i in SUBSET]
    if limit:
        questions = questions[:limit]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for mode in modes:
        print(f"\n=== {MODE_LABELS[mode]} ===")
        rows = run_pipeline(mode, questions)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / f"{mode}_reponses.csv", index=False)  # sauvegarde avant Ragas
        print("  Calcul des métriques Ragas…")
        df = ragas_scores(rows)
        df.to_csv(RESULTS_DIR / f"{mode}.csv", index=False)
        frames[mode] = df
    # Approches non relancées : on reprend leurs résultats précédents (CSV) pour le résumé global
    for mode in MODES:
        if mode not in frames and (RESULTS_DIR / f"{mode}.csv").exists():
            frames[mode] = pd.read_csv(RESULTS_DIR / f"{mode}.csv")
    frames = {m: frames[m] for m in MODES if m in frames}
    summary = summarize(frames)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, RESULTS_DIR / "ragas_scores.png")
    return summary
