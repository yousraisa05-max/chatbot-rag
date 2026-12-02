# Évaluation du chatbot RAG

Ce dossier mesure la qualité du chatbot sur un jeu de 20 questions annotées, avec plusieurs réglages.

## Contenu

| Fichier | Rôle |
|---|---|
| `questions.csv` | 20 questions (français et anglais), réponses attendues, pages attendues |
| `evaluate.py` | script d'évaluation |
| `resultats.md` | tableau de résultats (généré par le script) |
| `resultats_detail.csv` | résultat de chaque question, avec la réponse du chatbot (généré) |

## Document de référence

Tao C. et al. (2010), *CNTRO: A Semantic Web Ontology for Temporal Relation Inferencing in Clinical Narratives*, Mayo Clinic. PDF de 5 pages, en anglais. Il n'est pas inclus dans ce dépôt (droit d'auteur) : télécharge-le et enregistre-le sous `evaluation/CNTRO.pdf`.

## Lancer l'évaluation

```bash
# depuis la racine du projet, environnement virtuel activé, clé dans .env
python evaluation/evaluate.py

# recherche seule (sans clé API ni appel à Mistral)
python evaluation/evaluate.py --sans-llm

# sous-ensemble de réglages
python evaluation/evaluate.py --ks 3 5 --langues fr --chunk-sizes 1000
```

Par défaut : `chunk_size` 500 et 1000, `k` 3, 5 et 10, questions en français et en anglais, soit 12 réglages. Les réponses du chatbot sont mises en cache (`cache.json`) : si le script s'arrête, relance-le et il reprend où il en était.

## Ce qui est mesuré

- **Hit@k** : la page qui contient la réponse figure-t-elle parmi les k chunks retrouvés ? Mesure la qualité de la recherche. Calculé sur les 18 questions qui ont une réponse dans le document.
- **Score réponse** : une note de 0, 0,5 ou 1 donnée par un modèle correcteur (Mistral) en comparant la réponse du chatbot à la réponse attendue.
- **Refus OK** : pour les 2 questions dont la réponse n'est pas dans le document, le chatbot dit-il qu'il ne trouve pas l'information (au lieu d'inventer) ?

## Limites à garder en tête

- Un seul document et 20 questions : l'échantillon est petit, les écarts de quelques points ne sont pas significatifs.
- Le correcteur est un modèle de langage de la même famille que celui qui répond : il peut être trop indulgent. Relis à la main un échantillon de réponses dans `resultats_detail.csv`.
- Le PDF est en deux colonnes : l'extraction du texte peut mélanger des lignes, ce qui pénalise la recherche.
- Les 2 questions sans réponse donnent un taux de refus sur 2 seulement.
