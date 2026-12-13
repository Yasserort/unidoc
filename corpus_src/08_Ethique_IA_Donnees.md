# Séminaire — Éthique de l'IA et gouvernance des données

## 1. Les biais des modèles

Les modèles d'apprentissage automatique reproduisent les biais présents dans leurs données d'entraînement. Un modèle de langage entraîné sur des textes du web peut associer des professions à un genre ou véhiculer des stéréotypes. L'audit des biais consiste à mesurer les écarts de performance ou de comportement entre groupes.

## 2. La confidentialité des données

Les données personnelles doivent être protégées. Envoyer des documents internes à une API externe pose un risque de fuite. Une architecture RAG permet de garder les documents dans une base interne et de ne transmettre au modèle que les passages nécessaires. On peut aussi utiliser un modèle hébergé localement.

## 3. La transparence et la traçabilité

Un système d'IA utilisé pour prendre des décisions doit pouvoir expliquer ses réponses. Citer les sources utilisées, comme le fait un système RAG, améliore la confiance des utilisateurs et permet de vérifier les réponses.

## 4. La sécurité des LLMs

Les LLMs sont exposés aux attaques par injection de prompt : un texte malveillant caché dans un document peut détourner les instructions du modèle. Dans un système RAG, un document indexé peut contenir une telle injection. Les garde-fous comme Llama Guard filtrent les entrées et les sorties du modèle.

## 5. L'impact environnemental

L'entraînement et l'utilisation des grands modèles consomment beaucoup d'énergie. Choisir un modèle plus petit, quantifier les poids ou limiter les appels inutiles au LLM réduit cette consommation.
