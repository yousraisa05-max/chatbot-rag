"""
Évaluation du chatbot RAG sur un jeu de questions annotées.

Pour chaque combinaison (taille des chunks, k, langue de la question), le script mesure :
  - la recherche : la bonne page est-elle parmi les k chunks retrouvés ? (hit@k)
  - la réponse   : note 0 / 0,5 / 1 donnée par un modèle "correcteur" (LLM-juge),
                   à comparer à la réponse attendue
  - les questions sans réponse : le système dit-il qu'il ne trouve pas l'information ?

Exemples :
    python evaluation/evaluate.py                       # tout (recherche + réponses)
    python evaluation/evaluate.py --sans-llm            # recherche seule, sans clé API
    python evaluation/evaluate.py --ks 3 5 --langues fr # sous-ensemble de réglages

Le PDF de l'article n'est pas publié (droit d'auteur) : place-le dans evaluation/CNTRO.pdf
ou indique son chemin avec --pdf.
"""

import argparse
import csv
import json
import os
import re
import statistics
import time
from collections import defaultdict

DOSSIER = os.path.dirname(os.path.abspath(__file__))

# Mêmes réglages que l'application (RAG_upload.py)
MODELE_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
MODELE_MISTRAL = "mistral-small-latest"

# Doit rester identique au PROMPT de RAG_upload.py
PROMPT_RAG = """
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
"""

PROMPT_JUGE = """Tu es un correcteur strict. On te donne une question, la réponse de référence et la réponse d'un système.
Note la réponse du système :
- 1   : correcte et complète par rapport à la référence (éléments essentiels présents, aucune erreur)
- 0.5 : partielle (il manque une partie des éléments essentiels, ou un détail est faux)
- 0   : fausse, hors sujet, ou le système dit qu'il ne trouve pas l'information
Réponds uniquement par 0, 0.5 ou 1, sans aucun autre texte.

Question : {question}

Réponse de référence : {reference}

Réponse du système : {reponse}
"""

MARQUEURS_REFUS = ["ne trouve pas", "not find", "cannot find", "can't find", "aucune information"]


# ---------------------------------------------------------------------------
# Fonctions simples (sans dépendance lourde)
# ---------------------------------------------------------------------------

def lire_questions(chemin):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))
    for q in questions:
        q["pages"] = {int(p) for p in q["pages_attendues"].split(";") if p.strip()}
        q["sans_reponse"] = q["sans_reponse"].strip() == "1"
    return questions


def est_refus(texte):
    texte = texte.lower()
    return any(m in texte for m in MARQUEURS_REFUS)


def lire_note(sortie):
    """Extrait 0, 0.5 ou 1 de la sortie du correcteur (None si illisible)."""
    m = re.search(r"0[.,]5|1|0", sortie.strip())
    if not m:
        return None
    return float(m.group(0).replace(",", "."))


def moyenne(valeurs):
    valeurs = [v for v in valeurs if v is not None]
    return statistics.mean(valeurs) if valeurs else None


def pct(x):
    return "-" if x is None else f"{100 * x:.0f} %"


def resumer(lignes):
    """Une ligne de résumé par (chunk_size, k, langue)."""
    groupes = defaultdict(list)
    for l in lignes:
        groupes[(l["chunk_size"], l["k"], l["langue"])].append(l)

    resume = []
    for (cs, k, lang), ls in sorted(groupes.items()):
        avec = [l for l in ls if not l["sans_reponse"]]
        sans = [l for l in ls if l["sans_reponse"]]
        resume.append({
            "chunk_size": cs,
            "k": k,
            "langue": lang,
            "hit": moyenne([l["hit"] for l in avec]),
            "score": moyenne([l["score"] for l in avec]),
            "refus_ok": sum(1 for l in sans if l["score"] == 1) if any(l["score"] is not None for l in sans) else None,
            "n_sans": len(sans),
            "n_avec": len(avec),
        })
    return resume


def ecrire_markdown(resume, chemin, n_questions):
    lignes = [
        "# Résultats de l'évaluation",
        "",
        f"{n_questions} questions sur un seul document (article CNTRO, 5 pages) : "
        "petit échantillon, à lire comme un ordre de grandeur.",
        "",
        "- **Hit@k** : part des questions dont la bonne page figure parmi les k chunks retrouvés.",
        "- **Score réponse** : note moyenne (0 / 0,5 / 1) donnée par un modèle correcteur.",
        "- **Refus OK** : questions sans réponse dans le document pour lesquelles le système dit "
        "bien qu'il ne trouve pas l'information.",
        "",
        "| Taille chunk | k | Langue | Hit@k | Score réponse | Refus OK |",
        "|---|---|---|---|---|---|",
    ]
    for r in resume:
        refus = "-" if r["refus_ok"] is None else f"{r['refus_ok']}/{r['n_sans']}"
        lignes.append(
            f"| {r['chunk_size']} | {r['k']} | {r['langue'].upper()} | {pct(r['hit'])} | {pct(r['score'])} | {refus} |"
        )
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("\n".join(lignes) + "\n")


# ---------------------------------------------------------------------------
# Partie qui utilise LangChain / Mistral
# ---------------------------------------------------------------------------

def construire_index(pages, chunk_size, embeddings):
    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_size // 5)
    chunks = splitter.split_documents(pages)
    store = Chroma.from_documents(chunks, embeddings, collection_name=f"eval_{chunk_size}")
    return store, len(chunks)


def appeler_llm(llm, prompt, essais=5):
    """Appel avec nouvelles tentatives (limites de débit de l'API)."""
    for i in range(essais):
        try:
            return llm.invoke(prompt).content
        except Exception as e:
            if i == essais - 1:
                raise
            attente = 2 ** (i + 1)
            print(f"   erreur API ({e}) - nouvel essai dans {attente}s")
            time.sleep(attente)


def formater_contexte(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source', 'document')}, page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


def main():
    parser = argparse.ArgumentParser(description="Évaluation du chatbot RAG")
    parser.add_argument("--pdf", default=os.path.join(DOSSIER, "CNTRO.pdf"))
    parser.add_argument("--questions", default=os.path.join(DOSSIER, "questions.csv"))
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[500, 1000])
    parser.add_argument("--ks", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--langues", nargs="+", default=["fr", "en"], choices=["fr", "en"])
    parser.add_argument("--sans-llm", action="store_true", help="mesurer seulement la recherche (pas de clé API)")
    parser.add_argument("--modele-juge", default=MODELE_MISTRAL)
    parser.add_argument("--pause", type=float, default=0.5, help="pause entre deux appels API (secondes)")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv(os.path.join(DOSSIER, "..", ".env"))
    load_dotenv()

    from langchain_community.document_loaders import PyPDFLoader
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_huggingface import HuggingFaceEmbeddings

    if not os.path.exists(args.pdf):
        raise SystemExit(f"PDF introuvable : {args.pdf} (voir l'en-tête du script)")

    llm = juge = None
    if not args.sans_llm:
        if not os.environ.get("MISTRAL_API_KEY"):
            raise SystemExit("MISTRAL_API_KEY manquante (ou utilise --sans-llm).")
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=MODELE_MISTRAL, temperature=0)
        juge = ChatMistralAI(model=args.modele_juge, temperature=0)

    questions = lire_questions(args.questions)
    pages = PyPDFLoader(args.pdf).load()
    for p in pages:
        p.metadata["source"] = os.path.basename(args.pdf)
    print(f"{len(questions)} questions, {len(pages)} pages dans le PDF")

    embeddings = HuggingFaceEmbeddings(model_name=MODELE_EMBEDDINGS)
    prompt_rag = ChatPromptTemplate.from_template(PROMPT_RAG)
    k_max = max(args.ks)

    chemin_cache = os.path.join(DOSSIER, "cache.json")
    cache = json.load(open(chemin_cache, encoding="utf-8")) if os.path.exists(chemin_cache) else {}

    lignes = []
    for cs in args.chunk_sizes:
        store, n_chunks = construire_index(pages, cs, embeddings)
        print(f"\n== chunk_size={cs} ({n_chunks} chunks) ==")

        for lang in args.langues:
            # une seule recherche par question ; les résultats pour k plus petits en sont le début
            resultats = {q["id"]: store.similarity_search(q[f"question_{lang}"], k=k_max) for q in questions}

            for k in args.ks:
                print(f"-- k={k}, langue={lang}")
                for q in questions:
                    docs = resultats[q["id"]][:k]
                    pages_trouvees = {d.metadata.get("page", 0) + 1 for d in docs}
                    hit = None if q["sans_reponse"] else int(bool(pages_trouvees & q["pages"]))

                    reponse, score = "", None
                    if llm is not None:
                        cle = f"{cs}|{k}|{lang}|{q['id']}|{args.modele_juge}"
                        if cle not in cache:
                            question = q[f"question_{lang}"]
                            msg = prompt_rag.invoke({"context": formater_contexte(docs), "input": question})
                            reponse = appeler_llm(llm, msg)
                            time.sleep(args.pause)
                            if q["sans_reponse"]:
                                score = 1.0 if est_refus(reponse) else 0.0
                            else:
                                sortie = appeler_llm(juge, PROMPT_JUGE.format(
                                    question=question, reference=q["reponse_attendue"], reponse=reponse))
                                score = lire_note(sortie)
                                time.sleep(args.pause)
                            cache[cle] = {"reponse": reponse, "score": score}
                        reponse, score = cache[cle]["reponse"], cache[cle]["score"]

                    lignes.append({
                        "id": q["id"], "type": q["type"], "chunk_size": cs, "k": k, "langue": lang,
                        "sans_reponse": q["sans_reponse"], "pages_attendues": q["pages_attendues"],
                        "pages_trouvees": ";".join(map(str, sorted(pages_trouvees))),
                        "hit": hit, "score": score, "reponse": reponse,
                    })
                with open(chemin_cache, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False)

    # résultats détaillés + résumé
    chemin_detail = os.path.join(DOSSIER, "resultats_detail.csv")
    with open(chemin_detail, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)

    resume = resumer(lignes)
    chemin_md = os.path.join(DOSSIER, "resultats.md")
    ecrire_markdown(resume, chemin_md, len(questions))

    print("\n=== Résumé ===")
    print("chunk |  k | langue | Hit@k | Score | Refus OK")
    for r in resume:
        refus = "-" if r["refus_ok"] is None else f"{r['refus_ok']}/{r['n_sans']}"
        print(f"{r['chunk_size']:>5} | {r['k']:>2} | {r['langue']:>6} | {pct(r['hit']):>5} | {pct(r['score']):>5} | {refus}")
    print(f"\nFichiers écrits : {chemin_md}, {chemin_detail}")


if __name__ == "__main__":
    main()
