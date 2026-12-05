from datetime import datetime
from typing import Callable

from agents.comparison_agent import compare_research_idea
from agents.critical_reviewer import review_research_idea
from agents.gap_discovery_agent import discover_research_gaps
from agents.idea_analyzer import analyze_research_idea
from agents.improvement_agent import improve_research_idea
from agents.literature_explorer import generate_search_queries
from database.db import get_connection, load_papers
from slr.pipeline import run_collection, run_screening
from tests.sample_data import PAPER_PROFILES

AGENTS = [
    ("idea_analyzer", "Agent 1 · Idea Analyzer"),
    ("literature_explorer", "Agent 2 · Literature Explorer"),
    ("paper_analyzer", "Agent 3 · Paper Analyzer"),
    ("comparison", "Agent 4 · Comparison"),
    ("gap_discovery", "Agent 5 · Gap Discovery"),
    ("critical_reviewer", "Agent 6 · Critical Reviewer"),
    ("improvement", "Agent 7 · Improvement"),
]


def _profiles_from_papers(papers: list[dict], max_papers: int = 5) -> list[dict]:
    """Repli si le RAG/Qdrant n'est pas indexe : transforme les abstracts en profils exploitables."""
    profiles = []
    for p in papers[:max_papers]:
        pid = p.get("paper_id", f"P{len(profiles) + 1}")
        abstract = (p.get("abstract") or "").strip()
        profiles.append({
            "paper_id": pid,
            "problem": p.get("title", ""),
            "method": abstract[:280],
            "contributions": [p.get("title", "")],
            "limitations": [],
            "future_work": [],
            "evidence": [
                {
                    "evidence_id": f"E{len(profiles) + 1:03d}",
                    "paper_id": pid,
                    "text": abstract[:400] or p.get("title", ""),
                    "doi": p.get("doi"),
                    "section": "Abstract",
                    "page": None,
                    "retrieval_score": None,
                }
            ],
        })
    return profiles


def run_pipeline(
    research_idea: str,
    domain: str = "",
    objectives_hint: str = "",
    methods_hint: str = "",
    year_min: int = 2020,
    max_per_query: int = 10,
    screen_limit: int = 8,
    run_live_search: bool = False,
    on_step: Callable[[str, str, str], None] | None = None,
) -> dict:
    """Execute le pipeline multi-agent et notifie l'UI a chaque etape."""

    def notify(key: str, status: str, detail: str = ""):
        if on_step:
            on_step(key, status, detail)

    full_idea = research_idea.strip()
    if domain.strip():
        full_idea += f"\nDomain: {domain.strip()}"
    if objectives_hint.strip():
        full_idea += f"\nObjectives: {objectives_hint.strip()}"
    if methods_hint.strip():
        full_idea += f"\nMethods: {methods_hint.strip()}"

    # 1. Agent 1 — Research Idea Analyzer
    notify("idea_analyzer", "running", "Structuration de l'idée...")
    idea_profile = analyze_research_idea(full_idea)
    notify("idea_analyzer", "done", "Fiche de l'idée prête")

    # 2. Agent 2 — Literature Explorer (+ SLR pipeline optionnel)
    notify("literature_explorer", "running", "Génération des requêtes et sélection...")
    queries = generate_search_queries(idea_profile)
    if run_live_search:
        summary = run_collection([q["text"] for q in queries], year_min=year_min, max_per_query=max_per_query)
        run_screening(year_min=year_min, limit=screen_limit, delay=0.5)
        search_summary = (
            f"Collecte : {summary['trouves']} trouvés, {summary['uniques']} uniques, "
            f"{summary['total_en_base']} en base."
        )
    else:
        search_summary = "Requêtes générées (corpus local SQLite / démo utilisé sans nouvelle collecte API)."

    conn = get_connection()
    try:
        all_papers = [p.model_dump() for p in load_papers(conn)]
    finally:
        conn.close()

    selected_papers = [p for p in all_papers if p.get("included", True)]
    excluded_papers = [p for p in all_papers if not p.get("included", True)]
    search_results = {
        "search_queries": queries,
        "selected_papers": selected_papers,
        "excluded_papers": excluded_papers,
        "search_summary": search_summary,
    }
    notify("literature_explorer", "done", f"{len(queries)} requêtes · {len(selected_papers)} retenus")

    # 3. Agent 3 — Paper Analyzer (RAG si disponible, sinon fallback propre)
    notify("paper_analyzer", "running", "Analyse des articles...")
    paper_profiles = []
    try:
        from agents.paper_analyzer import analyze_paper
        from rag.evidence import EvidenceStore
        from rag.retriever import HybridRetriever

        retriever = HybridRetriever()
        store = EvidenceStore()
        try:
            for p in selected_papers[:5]:
                paper_profiles.append(analyze_paper(p["paper_id"], retriever=retriever, store=store))
        finally:
            retriever.close()
            store.close()
    except Exception:
        paper_profiles = _profiles_from_papers(selected_papers) if selected_papers else PAPER_PROFILES

    if not paper_profiles:
        paper_profiles = PAPER_PROFILES
    notify("paper_analyzer", "done", f"{len(paper_profiles)} article(s) analysé(s)")

    # 4. Agent 4 — Comparison
    notify("comparison", "running", "Comparaison avec la littérature...")
    comparison = compare_research_idea(idea_profile, paper_profiles).model_dump()
    notify("comparison", "done", "Comparaison terminée")

    # 5. Agent 5 — Gap Discovery
    notify("gap_discovery", "running", "Détection des lacunes et preuves...")
    gaps = discover_research_gaps(comparison, paper_profiles).model_dump()
    notify("gap_discovery", "done", f"{len(gaps.get('research_gaps', []))} lacune(s)")

    # 6. Agent 6 — Critical Reviewer
    notify("critical_reviewer", "running", "Revue critique...")
    review = review_research_idea(
        idea_profile, comparison, gaps, corpus_size=len(paper_profiles)
    ).model_dump()
    notify("critical_reviewer", "done", f"Faisabilité : {review.get('feasibility_level')}")

    # 7. Agent 7 — Improvement
    notify("improvement", "running", "Génération et classement des améliorations...")
    improvements = improve_research_idea(
        idea_profile, gaps, review, corpus_size=len(paper_profiles)
    ).model_dump()
    notify("improvement", "done", f"{len(improvements.get('improvements', []))} piste(s)")

    return {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mode": "live" if run_live_search else "hybrid",
        "domain": domain.strip() or "Computer Science",
        "research_idea": research_idea.strip(),
        "idea_profile": idea_profile,
        "search_results": search_results,
        "paper_profiles": paper_profiles,
        "comparison_results": comparison,
        "research_gaps": gaps,
        "critical_review": review,
        "improvements": improvements,
        "decisions": {},
    }