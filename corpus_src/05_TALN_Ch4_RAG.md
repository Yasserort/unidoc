# Cours TALN — Chapitre 4 : Génération augmentée par la recherche (RAG)

## 1. Principe

Le RAG (Retrieval-Augmented Generation), introduit par Lewis et al. en 2020, combine un système de recherche d'information et un modèle de génération. Avant de répondre, le système recherche dans une base documentaire les passages pertinents et les ajoute au prompt du LLM. La réponse s'appuie ainsi sur des sources vérifiables.

## 2. Le pipeline de base

L'indexation comprend trois étapes : l'extraction du texte des documents, le découpage en passages (chunking) et le calcul d'un embedding pour chaque passage, stocké dans une base vectorielle comme Chroma ou Qdrant. Lors d'une requête, la question est convertie en embedding avec le même modèle, puis les k passages les plus proches selon la similarité cosinus sont transmis au LLM avec la question.

## 3. Les limites du RAG naïf

La recherche vectorielle peut ramener des passages proches mais non pertinents, ce qui introduit du bruit. Une question courte peut être éloignée, dans l'espace vectoriel, du passage qui contient la réponse. Enfin, le RAG naïf échoue sur les questions qui demandent une vision globale du corpus, car il ne transmet au modèle que quelques passages.

## 4. Les techniques avancées

L'expansion de requêtes génère plusieurs reformulations de la question. HyDE (Hypothetical Document Embeddings, Gao et al., 2022) demande au LLM d'écrire une réponse hypothétique et recherche les documents proches de cette réponse. La recherche hybride combine la recherche dense et la recherche lexicale BM25, puis fusionne les classements avec la Reciprocal Rank Fusion (RRF). Enfin, un reranker de type cross-encoder réordonne les candidats en lisant ensemble la question et chaque passage.

## 5. GraphRAG

GraphRAG, proposé par Microsoft Research (Edge et al., 2024), construit un graphe de connaissances à partir du corpus grâce à un LLM, détecte des communautés d'entités avec l'algorithme de Leiden et rédige un résumé par communauté. Ces résumés permettent de répondre à des questions globales par une approche map-reduce.

## 6. L'évaluation

Le framework Ragas (Es et al., 2023) évalue un système RAG avec un LLM juge. La fidélité (Faithfulness) mesure si la réponse est appuyée par le contexte. La pertinence de la réponse (Answer Relevance) mesure si la réponse traite la question. La précision du contexte (Context Precision) mesure si les passages pertinents sont classés en tête.
