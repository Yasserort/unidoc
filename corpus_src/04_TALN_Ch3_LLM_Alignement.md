# Cours TALN — Chapitre 3 : Grands modèles de langage et alignement

## 1. Des modèles pré-entraînés aux LLMs

Les grands modèles de langage (LLMs) sont des Transformers à décodeur seul contenant des milliards de paramètres. Les lois d'échelle (Kaplan et al., 2020) montrent que la performance s'améliore de façon régulière avec la taille du modèle, la quantité de données et la puissance de calcul. GPT-3 a montré l'apprentissage en contexte : le modèle réalise une tâche à partir de quelques exemples donnés dans le prompt, sans mise à jour des poids.

## 2. Les limites d'un LLM brut

Un LLM pré-entraîné complète du texte mais ne suit pas forcément les instructions. Il peut produire des contenus faux ou nuisibles. Il a une date de coupure : il ignore tout ce qui s'est passé après son entraînement et ne connaît pas les documents privés d'une organisation. Enfin, il peut halluciner, c'est-à-dire générer avec assurance des faits inventés.

## 3. L'alignement

L'alignement vise un modèle utile, honnête et inoffensif (critères HHH). Il commence par un fine-tuning supervisé (SFT) sur des paires instruction-réponse. Le RLHF entraîne ensuite un modèle de récompense à partir de préférences humaines, puis optimise le LLM avec PPO sous une pénalité de divergence KL. DPO (Direct Preference Optimization) simplifie ce processus en optimisant directement le modèle sur des paires de réponses préférées et rejetées, sans modèle de récompense séparé.

## 4. Le fine-tuning efficace

Réentraîner tous les poids d'un LLM est très coûteux. LoRA gèle les poids d'origine et apprend une mise à jour de faible rang sous la forme du produit de deux petites matrices. QLoRA combine LoRA avec une quantification des poids en 4 bits (format NF4), ce qui permet d'adapter de grands modèles sur un seul GPU.

## 5. Fine-tuning ou RAG ?

Le fine-tuning modifie le comportement et le style du modèle, mais il est peu adapté pour ajouter des connaissances factuelles qui changent souvent. La génération augmentée par la recherche (RAG) apporte au modèle des connaissances externes, à jour et traçables, sans modifier ses poids.
