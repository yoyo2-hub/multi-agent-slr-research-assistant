"""
graph/nodes.py - Les NODES du workflow : un node = un poste de la chaine de montage.

Un node est une simple fonction Python qui :
  1. lit dans le dossier (state) ce dont l'agent a besoin,
  2. appelle l'agent,
  3. renvoie UNIQUEMENT les cases du dossier qu'il met a jour.

Les reglages (recherche en ligne ou non, annee minimale, nombre d'articles a analyser...)
ne sont pas dans le dossier : ils passent par config={"configurable": {...}} au lancement.
Valeurs par defaut : DEFAULT_OPTIONS ci-dessous.
"""
import logging

from langchain_core.runnables import RunnableConfig

from agents.comparison_agent import compare_research_idea
from agents.critical_reviewer import review_research_idea
from agents.gap_discovery_agent import discover_research_gaps
from agents.idea_analyzer import analyze_research_idea
from agents.improvement_agent import improve_research_idea
from agents.literature_explorer import generate_search_queries
from database.db import get_connection, load_papers
from graph.state import ResearchState
from slr.pipeline import run_collection, run_screening

logger = logging.getLogger(__name__)

DEFAULT_OPTIONS = {
    "run_live_search": False,       # True : interroge vraiment les APIs (arXiv, OpenAlex...) et fait le screening
    "year_min": 2020,               # annee minimale des articles
    "max_per_query": 10,            # nombre maximum d'articles par requete
    "screen_limit": 8,              # nombre maximum d'articles a screener
    "max_papers": 5,                # nombre maximum d'articles analyses par l'Agent 3
    "max_verification_loops": 1,    # nombre maximum de boucles de verification demandees par l'Agent 6
}


def _options(config):
    """Reglages du lancement, avec les valeurs par defaut pour ceux qui ne sont pas donnes."""
    given = (config or {}).get("configurable") or {}
    return {name: given.get(name, default) for name, default in DEFAULT_OPTIONS.items()}


# ---------------------------------------------------------------------------
# Petits outils pour l'Agent 3 (analyse des articles)
# ---------------------------------------------------------------------------
def to_paper_profile(result, store):
    """Traduit la fiche de l'Agent 3 dans le format que les Agents 4 a 7 lisent.

    L'Agent 3 renvoie des phrases AVEC leurs preuves : {"text": "...", "evidence_ids": [...]}.
    Les Agents 4 a 7 attendent des phrases simples (str) et, a part, la liste des preuves
    avec leur texte complet. On aplatit donc les phrases et on va chercher chaque preuve
    dans le carnet (EvidenceStore).
    """

    def texts(findings):
        return [finding["text"] for finding in findings]

    evidence = []
    for evidence_id in result.get("evidence", []):
        found = store.get(evidence_id)
        if found is None:
            continue
        evidence.append(
            {
                "evidence_id": found.evidence_id,
                "paper_id": found.paper_id,
                "text": found.text,
                "doi": found.doi,
                "section": found.section,
                "page": found.page,
                "retrieval_score": found.retrieval_score,
            }
        )

    return {
        "paper_id": result["paper_id"],
        "problem": result["problem"]["text"],
        "method": result["method"]["text"],
        "contributions": texts(result["contributions"]),
        "datasets": texts(result["datasets"]),
        "metrics": texts(result["metrics"]),
        "results": texts(result["results"]),
        "limitations": texts(result["limitations"]),
        "future_work": texts(result["future_work"]),
        "evidence": evidence,
    }


def _profile_from_abstract(paper, number):
    """Plan B pour un article que le RAG ne connait pas : fiche minimale faite avec son resume.

    Les identifiants de preuve commencent par 'A' (A001...) pour ne jamais etre confondus
    avec ceux du carnet de preuves du RAG (E001...).
    """
    paper_id = paper["paper_id"]
    title = paper.get("title", "")
    abstract = (paper.get("abstract") or "").strip()
    return {
        "paper_id": paper_id,
        "problem": title,
        "method": abstract[:280],
        "contributions": [title],
        "limitations": [],
        "future_work": [],
        "evidence": [
            {
                "evidence_id": f"A{number:03d}",
                "paper_id": paper_id,
                "text": abstract[:400] or title,
                "doi": paper.get("doi"),
                "section": "Abstract",
                "page": None,
                "retrieval_score": None,
            }
        ],
    }


def _analyze_with_rag(papers):
    """Analyse les articles avec l'Agent 3 (RAG). Renvoie {paper_id: fiche} pour ceux qui ont reussi."""
    # Imports ici (et pas en haut du fichier) : le RAG est lourd a charger et peut ne pas etre installe.
    from agents.paper_analyzer import analyze_paper
    from rag.evidence import EvidenceStore
    from rag.retriever import HybridRetriever

    profiles = {}
    retriever = HybridRetriever()
    store = EvidenceStore()
    try:
        for paper in papers:
            try:
                result = analyze_paper(paper["paper_id"], retriever=retriever, store=store)
                profiles[paper["paper_id"]] = to_paper_profile(result, store)
            except Exception as error:  # un article qui echoue ne doit pas arreter les autres
                logger.warning("Agent 3 : analyse impossible pour %s (%s: %s)",
                               paper["paper_id"], type(error).__name__, str(error)[:150])
    finally:
        retriever.close()
        store.close()
    return profiles


# ---------------------------------------------------------------------------
# Les 7 nodes (un par agent)
# ---------------------------------------------------------------------------
def idea_analyzer_node(state: ResearchState) -> dict:
    """Agent 1 : lit research_idea, ecrit idea_profile."""
    return {"idea_profile": analyze_research_idea(state["research_idea"])}


def literature_explorer_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Agent 2 : lit idea_profile, ecrit search_results (requetes, articles trouves, retenus, exclus)."""
    options = _options(config)

    extra_queries = state.get("verification_queries") or []
    if extra_queries:
        queries = [{"text": q, "purpose": "verification"} for q in extra_queries]
        logger.info("Agent 2 (boucle de verification) : %d requete(s) ciblee(s) : %s", len(queries), extra_queries)
    else:
        queries = generate_search_queries(state["idea_profile"])

    if options["run_live_search"]:
        summary = run_collection(
            [query["text"] for query in queries],
            year_min=options["year_min"],
            max_per_query=options["max_per_query"],
        )
        run_screening(year_min=options["year_min"], limit=options["screen_limit"], delay=0.5)
        search_summary = (
            f"Collecte : {summary['trouves']} trouves, {summary['uniques']} uniques, "
            f"{summary['total_en_base']} en base."
        )
    else:
        search_summary = "Requetes generees (corpus local SQLite utilise, sans nouvelle collecte sur les APIs)."

    connection = get_connection()
    try:
        retrieved = [paper.model_dump() for paper in load_papers(connection)]
    finally:
        connection.close()

    return {
        "search_results": {
            "search_queries": queries,
            "retrieved_papers": retrieved,
            "selected_papers": [paper for paper in retrieved if paper.get("included", True)],
            "excluded_papers": [paper for paper in retrieved if not paper.get("included", True)],
            "search_summary": search_summary,
        }
    }


def paper_analyzer_node(state: ResearchState, config: RunnableConfig) -> dict:
    """Agent 3 : lit search_results, ecrit paper_profiles (une fiche par article retenu)."""
    options = _options(config)
    selected = (state.get("search_results") or {}).get("selected_papers", [])[: options["max_papers"]]

    try:
        analyzed = _analyze_with_rag(selected)
    except Exception as error:  # RAG non construit (pas de data/chunks.json, Qdrant absent...)
        logger.warning("RAG indisponible (%s: %s) : fiches faites a partir des resumes.",
                       type(error).__name__, str(error)[:150])
        analyzed = {}

    profiles = []
    for number, paper in enumerate(selected, start=1):
        profiles.append(analyzed.get(paper["paper_id"]) or _profile_from_abstract(paper, number))
    return {"paper_profiles": profiles}


def comparison_node(state: ResearchState) -> dict:
    """Agent 4 : lit idea_profile et paper_profiles, ecrit comparison_results."""
    comparison = compare_research_idea(state["idea_profile"], state["paper_profiles"])
    return {"comparison_results": comparison.model_dump()}


def gap_discovery_node(state: ResearchState) -> dict:
    """Agent 5 : lit comparison_results et paper_profiles, ecrit research_gaps."""
    gaps = discover_research_gaps(state["comparison_results"], state["paper_profiles"])
    return {"research_gaps": gaps.model_dump()}


def critical_reviewer_node(state: ResearchState) -> dict:
    """Agent 6 : lit idea_profile, comparison_results et research_gaps, ecrit critical_review."""
    review = review_research_idea(
        state["idea_profile"],
        state["comparison_results"],
        state["research_gaps"],
        corpus_size=len(state["paper_profiles"]),
    )
    return {"critical_review": review.model_dump()}


def improvement_node(state: ResearchState) -> dict:
    """Agent 7 : lit idea_profile, research_gaps et critical_review, ecrit improvements."""
    improvements = improve_research_idea(
        state["idea_profile"],
        state["research_gaps"],
        state["critical_review"],
        corpus_size=len(state["paper_profiles"]),
    )
    return {"improvements": improvements.model_dump()}


# ---------------------------------------------------------------------------
# Etape 6.4 : Routage conditionnel, boucles de verification et journalisation
# ---------------------------------------------------------------------------
def route_after_review(state: ResearchState, config: RunnableConfig) -> str:
    """Decide apres l'Agent 6 s'il faut boucler pour verifier des preuves ou passer a l'Agent 7."""
    options = _options(config)
    loops = state.get("verification_loops", 0)
    review = state.get("critical_review") or {}
    requests = review.get("verification_requests") or []

    if loops >= options["max_verification_loops"]:
        logger.info(
            "Decision routage : plafond de boucles atteint (%d/%d) -> passage a 'improvement'.",
            loops, options["max_verification_loops"],
        )
        return "improvement"

    kinds = {req.get("kind") for req in requests if isinstance(req, dict)}
    if "search_more_literature" in kinds:
        logger.info("Decision routage : Agent 6 demande une nouvelle recherche -> boucle 'reverify'.")
        return "reverify"
    if "check_evidence" in kinds or review.get("needs_more_evidence"):
        logger.info("Decision routage : Agent 6 demande une verification des preuves -> boucle 'reverify'.")
        return "reverify"

    logger.info("Decision routage : revue critique validee -> passage a 'improvement'.")
    return "improvement"


def prepare_reverification_node(state: ResearchState) -> dict:
    """Prepare la boucle de verification : incremente le compteur et extrait les requetes de l'Agent 6."""
    loops = state.get("verification_loops", 0) + 1
    requests = (state.get("critical_review") or {}).get("verification_requests") or []
    queries = [
        req["query"].strip()
        for req in requests
        if isinstance(req, dict) and req.get("kind") == "search_more_literature" and req.get("query")
    ]
    reasons = [req.get("reason", "") for req in requests if isinstance(req, dict) and req.get("reason")]
    logger.info("Boucle de verification #%d preparee (requetes=%s, raisons=%s)", loops, queries, reasons)
    return {
        "verification_loops": loops,
        "verification_queries": queries,
    }


def route_reverification_target(state: ResearchState) -> str:
    """Envoie vers Agent 2 (nouvelle recherche) si des requetes existent, sinon vers Agent 3 (preuves)."""
    requests = (state.get("critical_review") or {}).get("verification_requests") or []
    has_search = any(isinstance(r, dict) and r.get("kind") == "search_more_literature" for r in requests)
    target = "literature_explorer" if has_search else "paper_analyzer"
    logger.info("Cible de re-verification choisie : '%s'.", target)
    return target