# Cours d'apprentissage profond — Notions fondamentales

## 1. Le neurone artificiel et le perceptron multicouche

Un neurone artificiel calcule une somme pondérée de ses entrées, ajoute un biais et applique une fonction d'activation non linéaire. Un perceptron multicouche empile plusieurs couches de neurones. Les fonctions d'activation courantes sont ReLU, la sigmoïde et la tangente hyperbolique. Sans non-linéarité, un réseau profond serait équivalent à un modèle linéaire.

## 2. L'apprentissage par rétropropagation

L'entraînement minimise une fonction de perte, comme l'entropie croisée pour la classification. La rétropropagation calcule le gradient de la perte par rapport à chaque poids grâce à la règle de dérivation en chaîne. La descente de gradient stochastique et ses variantes, comme Adam, mettent à jour les poids par mini-lots.

## 3. Le surapprentissage et la régularisation

Un modèle qui apprend par cœur ses données d'entraînement généralise mal : c'est le surapprentissage. On le détecte en comparant la perte d'entraînement et la perte de validation. Les techniques de régularisation incluent le dropout, la pénalité L2 sur les poids, l'augmentation de données et l'arrêt précoce (early stopping).

## 4. Les réseaux convolutifs

Les réseaux de neurones convolutifs (CNN) appliquent des filtres partagés sur des fenêtres locales de l'image. Ils exploitent la structure spatiale et réduisent le nombre de paramètres. Les couches de pooling réduisent la résolution. Des architectures comme ResNet ajoutent des connexions résiduelles pour entraîner des réseaux très profonds.

## 5. Les réseaux récurrents

Les réseaux récurrents traitent des séquences en conservant un état caché. Le gradient peut disparaître ou exploser lors de la rétropropagation dans le temps. Les LSTM et les GRU utilisent des portes pour contrôler ce qui est mémorisé et oublié.
