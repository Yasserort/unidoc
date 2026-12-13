# Cours TALN — Chapitre 2 : L'architecture Transformer

## 1. Les limites des réseaux récurrents

Les RNN, LSTM et GRU traitent une séquence mot par mot. Ce traitement séquentiel empêche la parallélisation sur GPU, et les dépendances longues restent difficiles à apprendre malgré les mécanismes de portes des LSTM.

## 2. Le mécanisme d'attention

Le Transformer, proposé par Vaswani et al. en 2017 dans l'article « Attention Is All You Need », remplace la récurrence par l'auto-attention. Chaque token produit trois vecteurs : une requête Q, une clé K et une valeur V. L'attention calcule softmax(QK^T / racine(d_k)) V. La division par la racine de la dimension stabilise les gradients. L'attention multi-têtes exécute plusieurs attentions en parallèle pour capturer différents types de relations.

## 3. Les encodages positionnels

L'attention ne connaît pas l'ordre des mots. On ajoute donc une information de position. Le Transformer original utilise des encodages sinusoïdaux. Les modèles récents utilisent RoPE, qui applique une rotation aux requêtes et aux clés, ou ALiBi, qui ajoute une pénalité linéaire selon la distance entre tokens.

## 4. Les trois familles de modèles

Les modèles à encodeur seul, comme BERT, voient toute la phrase et sont pré-entraînés par masquage de mots (Masked Language Modeling). Ils sont adaptés à la classification et à la recherche d'information. Les modèles à décodeur seul, comme GPT, prédisent le token suivant avec un masque causal et sont adaptés à la génération. Les modèles encodeur-décodeur, comme T5 et BART, sont adaptés à la traduction et au résumé.

## 5. Le coût de l'attention

L'attention a un coût quadratique en mémoire et en calcul par rapport à la longueur de la séquence. FlashAttention réduit les accès mémoire grâce au tuilage, et les variantes MQA et GQA partagent les clés et les valeurs entre plusieurs têtes pour réduire la taille du cache KV pendant l'inférence.
