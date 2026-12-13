# Cours TALN — Chapitre 1 : Tokenisation et représentations vectorielles

## 1. Le rôle de la tokenisation

Avant tout traitement, un texte doit être découpé en unités appelées tokens. La tokenisation par mots produit un vocabulaire très grand et ne sait pas traiter les mots inconnus (problème OOV, Out-Of-Vocabulary). La tokenisation par caractères résout ce problème mais produit des séquences trop longues. Les modèles modernes utilisent donc une tokenisation en sous-mots.

## 2. Les algorithmes de sous-mots

Le Byte-Pair Encoding (BPE), utilisé par GPT, part des caractères et fusionne de façon itérative la paire de symboles la plus fréquente du corpus. WordPiece, utilisé par BERT, choisit la fusion qui maximise la vraisemblance du corpus. Unigram, implémenté dans SentencePiece et utilisé par T5 et LLaMA, part d'un grand vocabulaire et retire progressivement les tokens les moins utiles. SentencePiece traite le texte brut, espaces compris, ce qui le rend indépendant de la langue.

## 3. Les représentations distributionnelles

L'hypothèse distributionnelle affirme que des mots apparaissant dans des contextes similaires ont des sens proches. Word2Vec apprend des vecteurs denses avec deux architectures : CBOW, qui prédit un mot à partir de son contexte, et Skip-gram, qui prédit le contexte à partir d'un mot. GloVe factorise une matrice globale de cooccurrences. FastText ajoute des n-grammes de caractères, ce qui permet de représenter les mots inconnus.

## 4. Des embeddings statiques aux embeddings contextuels

Avec Word2Vec, un mot a un seul vecteur, quel que soit son sens : le mot « avocat » a la même représentation dans « l'avocat plaide » et « l'avocat est mûr ». Les modèles contextuels comme ELMo puis BERT produisent un vecteur différent selon la phrase. Les embeddings de phrases, comme Sentence-BERT, produisent un vecteur pour une phrase entière et sont la base de la recherche sémantique.

## 5. Mesurer la similarité

La similarité cosinus mesure l'angle entre deux vecteurs : elle vaut 1 pour deux vecteurs de même direction et 0 pour deux vecteurs orthogonaux. Elle est utilisée pour retrouver les phrases ou les documents les plus proches d'une requête. Pour accélérer la recherche dans des millions de vecteurs, on utilise des index approximatifs comme HNSW.
