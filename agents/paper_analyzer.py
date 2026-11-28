
<<<<<<< HEAD
"""
agents/paper_analyzer.py - AGENT 3 : Scientific Paper Analyzer.

Role : lire UN article du corpus et remplir sa "fiche de lecture" : probleme, methode,
contributions, datasets, metriques, resultats, limitations, travaux futurs.
Chaque phrase de la fiche est liee a des passages sources (preuves E001, E002...).

Comment ca marche (3 temps) :
    1. On pose 7 questions ciblees au RAG, uniquement sur CET article  -> des passages.
    2. Le LLM remplit la fiche en s'appuyant SEULEMENT sur ces passages numerotes.
    3. Le code verifie chaque citation : une phrase sans preuve valide est retiree.

Entree  : analyze_paper(paper_id: str)      exemple : "arxiv:2210.03629"
Sortie  : un dictionnaire (voir analyze_paper)

Pre-requis : le RAG doit etre construit (python -m rag.chunking puis python -m rag.indexing).
"""
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import get_llm
from rag.evidence import EvidenceStore, format_for_prompt
from rag.retriever import HybridRetriever

PASSAGES_PER_QUESTION = 2  # passages gardes pour chaque question (peu : on economise le quota du LLM)
NOT_STATED = "Not stated in the retrieved passages."

# Les 7 questions posees au RAG (en anglais : les articles et les embeddings sont en anglais)
ASPECT_QUESTIONS = {
    "problem": "What problem does this paper address and why does it matter?",
    "method": "What method, approach or architecture does the paper propose?",
    "contributions": "What are the main contributions of this paper?",
    "datasets": "Which datasets or benchmarks are used for the evaluation?",
    "metrics_results": "What evaluation metrics and experimental results are reported?",
    "limitations": "What are the limitations or weaknesses of the approach?",
    "future_work": "What future work or open problems are suggested?",
}


class Finding(BaseModel):
    """Une information extraite + les preuves qui la soutiennent."""

    text: str = Field(description="One short factual sentence in English, based only on the passages.")
    evidence_ids: List[str] = Field(
        description="IDs of the passages that support the sentence, copied exactly, e.g. ['E012', 'E015']."
    )


class PaperProfile(BaseModel):
    """La fiche de lecture d'un article (le contrat de sortie du LLM)."""

    problem: Finding = Field(description="The problem the paper addresses.")
    method: Finding = Field(description="The method or approach proposed.")
    contributions: List[Finding] = Field(description="The main claimed contributions (1 to 4).")
    datasets: List[Finding] = Field(description="Datasets or benchmarks named in the passages.")
    metrics: List[Finding] = Field(description="Evaluation metrics named in the passages.")
    results: List[Finding] = Field(description="Key results reported (0 to 4).")
    limitations: List[Finding] = Field(description="Limitations stated or clearly visible in the passages.")
    future_work: List[Finding] = Field(description="Future work stated in the passages.")


SYSTEM_PROMPT = f"""You are a careful scientific reader. You fill in the reading sheet of ONE paper \
using ONLY the numbered passages you are given.

Rules:
- Write in English. One short sentence per finding.
- Every finding MUST cite at least one passage in evidence_ids, using the exact ids shown \
in brackets (for example E012). Never invent an id.
- Do NOT use outside knowledge. If the passages do not say it, do not write it.
- If the passages do not contain a piece of information: use an empty list for list fields; \
for 'problem' and 'method', write the text "{NOT_STATED}" with an empty evidence_ids list.
- Datasets and metrics: only names that literally appear in the passages.
- Limitations and future work: only if they are stated or clearly visible. Do not guess."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Paper: {title}\n\nPassages:\n{passages}"),
    ]
)


def collect_passages(paper_id, retriever, store):
    """Temps 1 : pose les 7 questions au RAG (filtre sur cet article) et enregistre les preuves."""
    found = {}  # evidence_id -> preuve (un meme passage trouve deux fois n'est garde qu'une fois)
    for question in ASPECT_QUESTIONS.values():
        for evidence in store.collect(retriever, question, top_k=PASSAGES_PER_QUESTION, paper_id=paper_id):
            found.setdefault(evidence.evidence_id, evidence)
    return list(found.values())


def _valid_ids(finding, allowed_ids):
    """Garde seulement les citations qui existent vraiment dans les passages donnes au LLM."""
    valid = []
    for raw in finding.evidence_ids:
        evidence_id = raw.strip().strip("[]")
        if evidence_id in allowed_ids and evidence_id not in valid:
            valid.append(evidence_id)
    return valid


def check_profile(profile, allowed_ids):
    """Temps 3 : verifie les citations. Renvoie (fiche_verifiee, nombre_de_phrases_retirees)."""
    removed = 0
    checked = {}

    for name in ("problem", "method"):  # champs a une seule phrase
        finding = getattr(profile, name)
        ids = _valid_ids(finding, allowed_ids)
        if ids and finding.text.strip():
            checked[name] = {"text": finding.text.strip(), "evidence_ids": ids}
        else:
            if finding.text.strip() and finding.text.strip() != NOT_STATED:
                removed += 1  # le LLM affirmait quelque chose sans preuve valide
            checked[name] = {"text": NOT_STATED, "evidence_ids": []}

    for name in ("contributions", "datasets", "metrics", "results", "limitations", "future_work"):
        kept = []
        for finding in getattr(profile, name):
            ids = _valid_ids(finding, allowed_ids)
            if ids and finding.text.strip():
                kept.append({"text": finding.text.strip(), "evidence_ids": ids})
            else:
                removed += 1
        checked[name] = kept

    return checked, removed


def analyze_paper(paper_id: str, retriever=None, store=None) -> dict:
    """Analyse un article du corpus et renvoie sa fiche de lecture (dictionnaire).

    Cles : paper_id, title, problem, method, contributions, datasets, metrics, results,
    limitations, future_work, evidence (liste d'identifiants E###), removed_unsupported.
    """
    own_retriever, own_store = retriever is None, store is None
    if retriever is None:
        retriever = HybridRetriever()
    if store is None:
        store = EvidenceStore()

    try:
        evidences = collect_passages(paper_id, retriever, store)
        if not evidences:
            raise ValueError(
                f"Aucun passage trouve pour '{paper_id}'. L'article est-il bien dans data/chunks.json ? "
                "(les identifiants ressemblent a 'arxiv:2210.03629')"
            )
        chain = prompt | get_llm().with_structured_output(PaperProfile)
        profile = chain.invoke({"title": evidences[0].title, "passages": format_for_prompt(evidences)})
    finally:
        if own_retriever:
            retriever.close()
        if own_store:
            store.close()

    allowed_ids = {e.evidence_id for e in evidences}
    checked, removed = check_profile(profile, allowed_ids)

    cited = []  # tous les identifiants cites, sans doublon, dans l'ordre
    for value in checked.values():
        findings = [value] if isinstance(value, dict) else value
        for finding in findings:
            for evidence_id in finding["evidence_ids"]:
                if evidence_id not in cited:
                    cited.append(evidence_id)

    return {
        "paper_id": paper_id,
        "title": evidences[0].title,
        **checked,
        "evidence": sorted(cited),
        "removed_unsupported": removed,
    }


def show_result(result, store):
    """Affiche la fiche de lecture de facon lisible."""

    def line(label, findings):
        print(f"{label} :")
        if not findings:
            print("  (rien dans les passages)")
        for f in findings:
            print(f"  - {f['text']}  [{', '.join(f['evidence_ids'])}]")
        print()

    print(f"Titre : {result['title']}\n")
    line("PROBLEME", [result["problem"]])
    line("METHODE", [result["method"]])
    for key, label in (
        ("contributions", "CONTRIBUTIONS"), ("datasets", "DATASETS"), ("metrics", "METRIQUES"),
        ("results", "RESULTATS"), ("limitations", "LIMITATIONS"), ("future_work", "TRAVAUX FUTURS"),
    ):
        line(label, result[key])
    print(f"Preuves citees ({len(result['evidence'])}) :")
    for evidence_id in result["evidence"]:
        print(f"  {evidence_id}  {store.get(evidence_id).label()}")
    print(f"\nPhrases retirees faute de preuve valide : {result['removed_unsupported']}")


if __name__ == "__main__":
    # Test independant :  python -m agents.paper_analyzer
    # ou pour choisir l'article :  python -m agents.paper_analyzer arxiv:2210.03629
    import sys

    retriever = HybridRetriever()
    store = EvidenceStore()
    try:
        paper_id = sys.argv[1] if len(sys.argv) > 1 else retriever.chunks[0]["paper_id"]
        print(f"Article analyse : {paper_id}\n")
        show_result(analyze_paper(paper_id, retriever, store), store)
    finally:
        retriever.close()
        store.close()
=======
>>>>>>> origin/Kammoun
