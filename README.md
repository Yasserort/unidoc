# UniDoc — RAG naïf vs RAG avancé vs GraphRAG

Projet de démonstration de l'exposé **« RAG Avancé & GraphRAG »** (Groupe 8, module TALN, Dr. BOULAHIA Said Yacine, Master IA & Data Science, 2026/2027).

**Membres :** Baba Ishak (RAG naïf) · Roubehie Mohammed Amin (RAG avancé) · Hai Mohammed Amin (GraphRAG) · Ouaret Yasser (implémentation, démo & Ragas)

UniDoc est un assistant qui répond à des questions sur un corpus de PDF universitaires. Le projet compare trois approches sur les mêmes questions et les évalue avec **Ragas** :

| Approche | Ce qu'elle fait | Fichier |
|---|---|---|
| **RAG naïf** | Question → embedding → top-k par similarité cosinus (Chroma) → LLM | `unidoc/naive_rag.py` |
| **RAG avancé** | Reformulations + **HyDE** → recherche **hybride** (dense + **BM25**) → fusion **RRF** → **reranking** cross-encoder → LLM | `unidoc/advanced_rag.py` |
| **GraphRAG** | Extraction d'entités/relations par LLM → graphe → communautés de **Leiden** → rapports de communautés → recherche **globale** (map-reduce) ou **locale** | `unidoc/graphrag/` |

Les deux questions fil rouge de l'exposé :
- **Q1 (précise)** : « Quelle est la condition de rachat d'un module ? »
- **Q2 (globale)** : « Quels sont les grands thèmes abordés dans ce corpus ? »

---

## 1. Installation

Python **3.10 à 3.13**.

```bash
git clone https://github.com/Yasserort/unidoc.git
cd unidoc
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux / macOS : source .venv/bin/activate

# (Optionnel, Linux sans GPU) installer d'abord PyTorch CPU, beaucoup plus léger :
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### Configurer le LLM

```bash
cp .env.example .env      # Windows : copy .env.example .env
```

Puis ouvrez `.env` et choisissez **une** option :

- **Groq** (recommandé : gratuit avec un compte et très rapide) : créez une clé sur https://console.groq.com/keys et mettez-la dans `LLM_API_KEY`.
- **OpenAI** : décommentez le bloc OpenAI.
- **Ollama** (local, sans clé, plus lent) : installez Ollama, lancez `ollama pull qwen2.5:7b`, puis décommentez le bloc Ollama.

Le modèle d'embedding (`multilingual-e5-small`) et le reranker (`mmarco-mMiniLMv2`) sont **multilingues**, tournent sur CPU et se téléchargent automatiquement depuis Hugging Face au premier lancement (~600 Mo en tout).

---

## 2. Utilisation

### Étape 1 — Indexer les PDF

```bash
python -m unidoc ingest                     # découpage récursif (par défaut)
python -m unidoc ingest --chunking semantic # découpage sémantique (pour comparer)
```

### Étape 2 — Construire le graphe GraphRAG

```bash
python -m unidoc graph
```

C'est l'étape la plus coûteuse : le LLM lit chaque chunk pour extraire les entités, puis rédige un rapport par communauté. Les résultats sont **mis en cache** dans `storage/graphrag/` : si la commande s'interrompt (limite de débit de l'API), relancez-la, elle reprend là où elle s'était arrêtée. **À faire avant la présentation, pas en direct.**

### Étape 3 — Lancer l'interface de démonstration

```bash
streamlit run app.py
```

Quatre onglets :
1. **Comparer les approches** : boutons Q1 / Q2, les trois réponses côte à côte, avec les passages transmis au LLM et le temps de réponse.
2. **Pipeline avancé pas à pas** : reformulations, document HyDE, classements dense et BM25, scores RRF, scores du reranker.
3. **Graphe de connaissances** : graphe interactif coloré par communauté de Leiden + rapports de chaque communauté.
4. **Évaluation Ragas** : graphique et tableaux des scores.

La barre latérale permet d'activer ou de désactiver HyDE, BM25 ou le reranking pour montrer l'effet de chaque technique.

### En ligne de commande

```bash
python -m unidoc ask "Quelle est la condition de rachat d'un module ?"           # les 3 approches
python -m unidoc ask "Quels sont les grands thèmes abordés dans ce corpus ?" --mode graph-global
python -m unidoc ask "Qu'est-ce que HyDE ?" --mode advanced
```

### Étape 4 — Évaluer avec Ragas

```bash
python -m unidoc eval                         # 9 questions × 3 approches
python -m unidoc eval --modes naive advanced --limit 3   # test rapide
```

Résultats dans `eval/results/` : un CSV par approche (score de chaque question), `summary.json` (moyennes globales et par type de question) et `ragas_scores.png` (graphique prêt pour les slides).

Métriques :
- **Faithfulness** : part des affirmations de la réponse appuyées par le contexte récupéré (mesure anti-hallucination).
- **Answer Relevance** : la réponse traite-t-elle bien la question ?
- **Context Precision** : les passages utiles sont-ils classés en tête ? (calculée par rapport à une réponse de référence)

Le jeu de test (`eval/questions.json`) contient 6 questions **précises** et 3 questions **globales**, avec leurs réponses de référence. Pour GraphRAG, l'évaluation utilise la recherche locale sur les questions précises et la recherche globale sur les questions globales.

---

## 3. Le corpus

`data/corpus/` contient 8 PDF de démonstration (règlement des études, chapitres de cours de TALN, apprentissage profond, guide du PFE, éthique de l'IA). Le **règlement et le guide du PFE sont fictifs** et ont été écrits pour la démonstration. Les sources Markdown sont dans `corpus_src/` ; `python scripts/make_corpus.py` régénère les PDF.

Vous pouvez **ajouter vos propres PDF** (polycopiés, articles) dans `data/corpus/`, puis relancer `ingest` et `graph`. Un corpus plus grand rend l'écart entre les approches plus visible, mais augmente le coût de construction du graphe.

---

## 4. Architecture

```
unidoc-rag/
├── app.py                  # interface Streamlit de démonstration
├── unidoc/
│   ├── __main__.py         # commandes : ingest, graph, ask, eval
│   ├── config.py           # lecture du .env
│   ├── models.py           # LLM (API compatible OpenAI), embeddings, reranker
│   ├── prompts.py          # tous les prompts (en français)
│   ├── ingest.py           # PDF → chunks → embeddings → Chroma
│   ├── naive_rag.py        # RAG naïf
│   ├── advanced_rag.py     # HyDE, expansion, BM25, RRF, reranking
│   ├── graphrag/
│   │   ├── build.py        # extraction, graphe, Leiden hiérarchique, rapports
│   │   └── search.py       # recherche globale (map-reduce) et locale
│   └── evaluate.py         # évaluation Ragas + graphique
├── eval/questions.json     # jeu de test avec réponses de référence
├── data/corpus/            # PDF indexés
├── corpus_src/             # sources Markdown du corpus
├── scripts/make_corpus.py  # génération des PDF
└── tests/                  # tests avec modèles simulés (sans clé API)
```

### Détails d'implémentation

- **Découpage** : `SentenceSplitter` de LlamaIndex (256 tokens, chevauchement 40) ou `SemanticSplitterNodeParser` (coupure au 95ᵉ percentile des écarts de similarité entre phrases).
- **Base vectorielle** : Chroma persistante (`storage/chroma`), distance cosinus, index HNSW.
- **HyDE** : le LLM écrit un passage hypothétique ; on cherche les chunks proches de ce passage (en plus de la question et des reformulations).
- **RRF** : `score(d) = Σ 1 / (60 + rang(d))` sur toutes les listes (dense et BM25, pour chaque formulation). Implémentée à la main dans `reciprocal_rank_fusion()` pour être lisible.
- **Reranking** : cross-encoder multilingue appliqué aux 20 meilleurs candidats RRF, on garde les 5 meilleurs.
- **GraphRAG** : implémentation pédagogique fidèle au principe de Microsoft GraphRAG (Edge et al., 2024), pas la bibliothèque officielle : extraction JSON des entités, relations et affirmations ; fusion des entités ; Leiden (`leidenalg`) au niveau 0 puis dans les grandes communautés (niveau 1) ; un rapport par communauté ; recherche globale map-reduce avec notes d'utilité de 0 à 100.

---

## 5. Tests

Les tests remplacent le LLM, les embeddings et le reranker par des modèles simulés : ils vérifient tout le code **sans clé API ni téléchargement**.

```bash
python -m pytest tests -q
```

---

## 6. Limites connues

- Les réponses et les scores dépendent du LLM choisi : un petit modèle local (Ollama) produit parfois un JSON invalide lors de l'extraction GraphRAG ; ces chunks sont alors ignorés.
- Ragas utilise un LLM comme juge : les scores sont des approximations utiles pour **comparer** les approches, pas des mesures absolues.
- Avec les quotas gratuits d'une API, l'évaluation complète peut prendre plusieurs minutes ; augmentez `LLM_MIN_INTERVAL` dans `.env` en cas d'erreurs de limite de débit.

---

## Références

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Gao et al. (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE).
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.
- Edge et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization.* Microsoft Research.
- Traag, Waltman & van Eck (2019). *From Louvain to Leiden: guaranteeing well-connected communities.* Scientific Reports.
- Es et al. (2023). *Ragas: Automated Evaluation of Retrieval Augmented Generation.*
