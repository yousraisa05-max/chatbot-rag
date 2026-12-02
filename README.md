# Chatbot RAG : questions/réponses sur documents PDF

Application web de question/réponse basée sur le **RAG (Retrieval-Augmented Generation)**. On charge un ou plusieurs PDF (texte natif uniquement), on pose des questions en langage naturel, et le système répond en s'appuyant sur les passages retrouvés dans le document, avec le numéro de page des sources.

<!-- Ajouter ici une capture d'écran de l'application :
![Aperçu de l'application](docs/capture.png)
-->

## Comment ça fonctionne

Au lieu de demander au modèle de langage de répondre de mémoire, on lui fournit d'abord les passages pertinents du document. Cela limite les hallucinations et permet de citer les sources.

```
PDF uploadé
    ↓
Découpage en morceaux de texte (chunks)
    ↓
Transformation de chaque morceau en vecteur (embeddings)
    ↓
Stockage dans une base vectorielle (ChromaDB)
    ↓
Question de l'utilisateur
    ↓
Recherche des morceaux les plus proches sémantiquement
    ↓
Envoi des morceaux (avec source et page) + question à Mistral
    ↓
Réponse avec les pages citées
```

## Stack technique

| Technologie | Rôle | Pourquoi ce choix |
|---|---|---|
| Streamlit | Interface web | Prototypage rapide en Python |
| LangChain | Orchestration | Relie les composants du pipeline RAG |
| PyPDFLoader | Extraction du PDF | Lecture page par page, avec conservation des métadonnées |
| RecursiveCharacterTextSplitter | Découpage du texte | Coupe de préférence aux fins de paragraphe et de phrase |
| all-MiniLM-L6-v2 (Hugging Face) | Embeddings | Modèle léger (~90 Mo), tourne en local, sans clé API |
| ChromaDB | Base vectorielle | 100 % locale, aucune infrastructure à installer |
| Mistral AI | Génération de la réponse | Bon rapport qualité/coût, API simple |

## Installation

**Prérequis :** Python 3.10 ou supérieur, et une clé API Mistral (https://console.mistral.ai).

```bash
# 1. Cloner le projet
git clone https://github.com/<yousraisa05-max>/chatbot-rag.git
cd chatbot-rag

# 2. Créer et activer un environnement virtuel
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux

# 3. Installer les dépendances
pip install -r requirements.txt
```

### Configurer la clé API

Copie le fichier `.env.example` en `.env`, puis remplace la valeur par ta clé :

```
MISTRAL_API_KEY=ta_cle_api
```

Le fichier `.env` est ignoré par Git : la clé ne doit jamais être publiée.

### Lancer l'application

```bash
streamlit run RAG_upload.py
```

L'application s'ouvre sur http://localhost:8501.

## Utilisation

1. **Charger un PDF** : dans la barre latérale, clique sur « Browse files » et choisis un fichier.
2. **Indexer** : clique sur « Indexer ce document ». La première fois, le modèle d'embeddings se télécharge (~90 Mo, 1 à 2 minutes). Réindexer le même fichier ne crée pas de doublons.
3. **Poser une question** dans le champ de texte.
4. **Vérifier les sources** : l'encadré « Sources utilisées » montre les passages exacts, avec le fichier et la page.

## Structure du projet

```
chatbot-rag/
├── RAG_upload.py       # code de l'application
├── requirements.txt    # dépendances
├── .env.example        # modèle pour la clé API
├── .gitignore
├── README.md
└── chroma_db_data/     # base vectorielle (créée automatiquement, non versionnée)
```

## Paramètres configurables

Ils sont regroupés en haut de `RAG_upload.py` :

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `MODELE_MISTRAL` | `mistral-small-latest` | Modèle Mistral utilisé |
| `MODELE_EMBEDDINGS` | `all-MiniLM-L6-v2` | Modèle d'embeddings |
| `K_RETRIEVER` | 10 | Nombre de chunks envoyés à Mistral |
| `CHUNK_SIZE` | 1000 | Taille maximale d'un chunk (caractères) |
| `CHUNK_OVERLAP` | 200 | Chevauchement entre deux chunks |

## Vider la base de données

Supprime le dossier `chroma_db_data/` :

```bash
rmdir /s /q chroma_db_data     # Windows
rm -rf chroma_db_data          # Mac / Linux
```

## Confidentialité

Les extraits de documents retrouvés sont envoyés à l'API de Mistral pour générer la réponse. Les embeddings et la base vectorielle, eux, restent en local. À éviter pour des documents confidentiels.

## Limites actuelles

- **Compréhension sémantique partielle.** Le modèle d'embeddings est léger : les synonymes rares et les périphrases peuvent ne pas être retrouvés (par exemple « chat » et « félin »). Cette limite reste à mesurer.
- **Pas de filtre par document.** Quand plusieurs PDF sont indexés, la recherche porte sur tous à la fois, ce qui peut mélanger des sources. Les sources affichées indiquent au moins le fichier d'origine.
- **Découpage mécanique.** Le texte est découpé par taille fixe : tableaux, listes, titres et formules sont traités comme du texte brut et peuvent être coupés en morceaux sans sens.
- **Pas de mémoire conversationnelle.** Chaque question est traitée seule : les questions de suivi (« et en 2022 ? ») ne fonctionnent pas.
- **PDF scannés non supportés.** Sans couche texte, PyPDFLoader ne peut rien extraire (l'application affiche alors un message d'erreur).
- **Interface minimaliste.** Streamlit sert au prototypage : pas d'historique affiché, pas d'adaptation mobile.
- **Pas d'évaluation systématique pour l'instant.** La qualité est jugée à la main ; voir les améliorations ci-dessous.

## Améliorations envisagées

- **Évaluation sur un jeu de questions annotées** : mesurer si la bonne page est retrouvée (hit rate) et si la réponse est correcte et fidèle (avec Ragas ou une grille manuelle), pour comparer les réglages de `K_RETRIEVER` et `CHUNK_SIZE`.
- **Recherche hybride (dense + BM25)** avec fusion des résultats par Reciprocal Rank Fusion, pour mieux gérer les synonymes.
- **Mémoire conversationnelle** pour permettre des questions de suivi.
- **Gestion multi-documents** : une collection par document, avec choix du document interrogé.
- **Découpage sémantique** (`SemanticChunker`) à la place du découpage par taille fixe.
- **OCR** (Tesseract ou API de document intelligence) pour les PDF scannés.
- **Interface sur mesure** (FastAPI + React) avec historique et mise en surbrillance des sources.
