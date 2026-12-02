"""
Chatbot RAG : questions/réponses sur des documents PDF.

Pipeline : PDF -> découpage en chunks -> embeddings -> ChromaDB
           question -> recherche des chunks proches -> Mistral -> réponse avec pages citées

Lancement : streamlit run RAG_upload.py
"""

import hashlib
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================
#   PARAMETRES (tout se règle ici)
# ============================================

DOSSIER_BDD = "chroma_db_data"
MODELE_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
MODELE_MISTRAL = "mistral-small-latest"
CHUNK_SIZE = 1000       # taille maximale d'un morceau (en caractères)
CHUNK_OVERLAP = 200     # chevauchement entre deux morceaux consécutifs
K_RETRIEVER = 10        # nombre de morceaux envoyés à Mistral

# La clé API est lue dans la variable d'environnement MISTRAL_API_KEY
# ou dans un fichier .env (jamais écrite dans le code, jamais sur GitHub)
load_dotenv()

PROMPT = ChatPromptTemplate.from_template("""
Tu es un assistant expert en analyse de documents.
Réponds à la question en utilisant uniquement le contexte ci-dessous.

Règles importantes :
- Cite la page de chaque information utilisée, entre parenthèses, par exemple (page 3).
- Si la question utilise des synonymes ou des reformulations, cherche le concept équivalent dans le contexte.
- Si l'information n'est que partiellement présente ou déduite du contexte, dis-le clairement.
- Si le contexte ne contient aucune information liée à la question, réponds exactement : "Je ne trouve pas cette information dans le document."

Contexte :
{context}

Question :
{input}
""")

# ============================================
#   RESSOURCES MISES EN CACHE
#   (évite de tout recharger à chaque interaction)
# ============================================


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=MODELE_EMBEDDINGS)


@st.cache_resource
def load_vector_store():
    # charge (ou crée) la base vectorielle sur le disque
    return Chroma(
        persist_directory=DOSSIER_BDD,
        embedding_function=get_embeddings(),
    )


@st.cache_resource
def get_llm():
    return ChatMistralAI(model=MODELE_MISTRAL, temperature=0)


# ============================================
#   FONCTIONS UTILES
# ============================================


def numero_page(doc):
    """Numéro de page lisible (PyPDFLoader compte à partir de 0)."""
    return doc.metadata.get("page", 0) + 1


def formater_contexte(docs):
    """Assemble les chunks en indiquant leur source et leur page,
    pour que le modèle puisse citer les pages dans sa réponse."""
    return "\n\n".join(
        f"[{doc.metadata.get('source', 'document')}, page {numero_page(doc)}]\n{doc.page_content}"
        for doc in docs
    )


def indexer_pdf(pdf_bytes, pdf_name):
    """Découpe un PDF, vectorise les morceaux et les stocke dans ChromaDB.
    Retourne le nombre de chunks."""
    # PyPDFLoader a besoin d'un vrai fichier sur le disque
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        # étape 1 : on charge le PDF page par page
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.unlink(tmp_path)  # supprimé même en cas d'erreur

    if not any(page.page_content.strip() for page in pages):
        raise ValueError(
            "Aucun texte extrait : le PDF est probablement un scan (image). "
            "Seuls les PDF avec texte natif sont supportés."
        )

    # on garde le vrai nom du fichier dans les métadonnées
    for page in pages:
        page.metadata["source"] = pdf_name

    # étape 2 : on découpe en morceaux
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    # étape 3 : on vectorise et on stocke.
    # Les identifiants dépendent du contenu du fichier : réindexer le même PDF
    # remplace ses chunks au lieu de les dupliquer.
    empreinte = hashlib.sha1(pdf_bytes).hexdigest()[:12]
    ids = [f"{empreinte}-{i}" for i in range(len(chunks))]
    load_vector_store().add_documents(chunks, ids=ids)

    return len(chunks)


# ============================================
#   INTERFACE STREAMLIT
# ============================================

st.title("Chatbot RAG - Questions/Réponses sur documents PDF")

if not os.environ.get("MISTRAL_API_KEY"):
    st.error(
        "La clé API Mistral est introuvable. Définis la variable d'environnement "
        "MISTRAL_API_KEY ou crée un fichier .env (voir le README)."
    )
    st.stop()

# --- section upload dans la sidebar ---
with st.sidebar:
    st.header("📁 Charger un document")

    uploaded_file = st.file_uploader("Uploader un PDF", type=["pdf"])

    if uploaded_file and st.button("📥 Indexer ce document"):
        with st.spinner("Indexation en cours... (1-2 min la première fois)"):
            try:
                nb_chunks = indexer_pdf(uploaded_file.read(), uploaded_file.name)
                st.success(f"✅ {uploaded_file.name} indexé ({nb_chunks} chunks)")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Erreur pendant l'indexation : {e}")

# --- vérification qu'une base existe ---
if not os.path.exists(DOSSIER_BDD):
    st.info("👈 Commence par uploader un PDF dans la barre latérale.")
    st.stop()

retriever = load_vector_store().as_retriever(
    search_type="similarity",
    search_kwargs={"k": K_RETRIEVER},
)

# --- zone de question ---
st.divider()
user_question = st.text_input("Ta question :")

if user_question:
    try:
        # étape 1 : on récupère les morceaux pertinents depuis ChromaDB
        relevant_docs = retriever.invoke(user_question)

        if not relevant_docs:
            st.warning("Aucun document pertinent trouvé dans la base.")
        else:
            # étape 2 : on construit le contexte et on l'envoie à Mistral
            final_prompt = PROMPT.invoke({
                "context": formater_contexte(relevant_docs),
                "input": user_question,
            })

            with st.spinner("Mistral réfléchit..."):
                reponse = get_llm().invoke(final_prompt)
            st.write(reponse.content)

            # on affiche les sources pour vérifier que la réponse est bien fondée
            with st.expander("Sources utilisées"):
                for i, doc in enumerate(relevant_docs, start=1):
                    st.markdown(
                        f"**Morceau {i}** - {doc.metadata.get('source', 'document')}, "
                        f"page {numero_page(doc)} :"
                    )
                    st.text(doc.page_content)
                    st.divider()

    except Exception as e:
        st.error(f"Erreur : {e}")
