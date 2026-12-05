"""
graph/workflow.py - Construit le GRAPHE : le plan de la chaine de montage.

Etape 6.3 (flux de base) + Etape 6.4 (ameliorations) :
  - Transitions conditionnelles et boucle de verification depuis l'Agent 6 (critical_reviewer)
    vers l'Agent 2 (nouvelle recherche) ou l'Agent 3 (verification de preuves).
  - Reprise apres erreur transitoire (RetryPolicy) et journalisation des decisions.
  - Validation humaine (Human-in-the-Loop) via checkpointer MemorySaver et interrupt_before.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from graph.nodes import (
    comparison_node,
    critical_reviewer_node,
    gap_discovery_node,
    idea_analyzer_node,
    improvement_node,
    literature_explorer_node,
    paper_analyzer_node,
    prepare_reverification_node,
    route_after_review,
    route_reverification_target,
)
from graph.state import ResearchState

DEFAULT_RETRY = RetryPolicy(max_attempts=2)


def build_workflow(checkpointer=None, interrupt_before=None):
    """Construit et compile le graphe multi-agent (avec checkpointer/interruptions en option)."""
    builder = StateGraph(ResearchState)

    # 1) Les postes de travail (nodes) avec politique de reprise apres erreur
    builder.add_node("idea_analyzer", idea_analyzer_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("literature_explorer", literature_explorer_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("paper_analyzer", paper_analyzer_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("comparison", comparison_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("gap_discovery", gap_discovery_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("critical_reviewer", critical_reviewer_node, retry_policy=DEFAULT_RETRY)
    builder.add_node("prepare_reverification", prepare_reverification_node)
    builder.add_node("improvement", improvement_node, retry_policy=DEFAULT_RETRY)

    # 2) Les fleches entre les postes (edges + transitions conditionnelles 6.4)
    builder.add_edge(START, "idea_analyzer")
    builder.add_edge("idea_analyzer", "literature_explorer")
    builder.add_edge("literature_explorer", "paper_analyzer")
    builder.add_edge("paper_analyzer", "comparison")
    builder.add_edge("comparison", "gap_discovery")
    builder.add_edge("gap_discovery", "critical_reviewer")

    builder.add_conditional_edges(
        "critical_reviewer",
        route_after_review,
        {
            "reverify": "prepare_reverification",
            "improvement": "improvement",
        },
    )
    builder.add_conditional_edges(
        "prepare_reverification",
        route_reverification_target,
        {
            "literature_explorer": "literature_explorer",
            "paper_analyzer": "paper_analyzer",
        },
    )
    builder.add_edge("improvement", END)

    # 3) Compilation du graphe
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


# Graphe principal (mode automatique) et graphe avec validation humaine (HITL)
workflow = build_workflow()
workflow_hitl = build_workflow(
    checkpointer=MemorySaver(),
    interrupt_before=["critical_reviewer", "improvement"],
)


if __name__ == "__main__":
    # Test complet :   python -m graph.workflow            (corpus local, sans recherche en ligne)
    # Avec recherche : python -m graph.workflow --live     (interroge vraiment les APIs bibliographiques)
    # Avec HITL :      python -m graph.workflow --hitl     (pause avant critique et amelioration)
    import logging
    import sys

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    idea = (
        "Utiliser un agent RAG avec LangGraph pour detecter automatiquement des lacunes "
        "de recherche dans des articles de cybersecurite, avec des preuves tracables."
    )
    # max_papers=3 : on n'analyse que 3 articles pour garder ce test rapide et economiser le quota du LLM
    options = {"run_live_search": "--live" in sys.argv, "max_papers": 3}
    use_hitl = "--hitl" in sys.argv

    print(f"Idee de depart : {idea}")
    print(f"Reglages : {options} | HITL : {use_hitl}\n")

    active_graph = workflow_hitl if use_hitl else workflow
    run_config = {"configurable": {**options, "thread_id": "cli-session-1"}}

    final_state = {"research_idea": idea}
    payload = {"research_idea": idea}
    while True:
        for update in active_graph.stream(payload, config=run_config, stream_mode="updates"):
            for node_name, changes in update.items():
                if isinstance(changes, dict):
                    print(f"[ok] {node_name:<22} remplit : {', '.join(changes)}")
                    final_state.update(changes)

        if not use_hitl:
            break
        snapshot = active_graph.get_state(run_config)
        if not snapshot.next:
            break
        input(f"\n[PAUSE HITL] Prochaine etape : {snapshot.next}. Appuyez sur Entree pour continuer...")
        payload = None  # reprend l'execution depuis le checkpoint

    search = final_state.get("search_results", {})
    print("\nResume :")
    print(f"  requetes generees      : {len(search.get('search_queries', []))}")
    print(f"  articles retenus       : {len(search.get('selected_papers', []))}")
    print(f"  fiches d'articles      : {len(final_state.get('paper_profiles', []))}")
    print(f"  lacunes candidates     : {len(final_state.get('research_gaps', {}).get('research_gaps', []))}")
    print(f"  pistes d'amelioration  : {len(final_state.get('improvements', {}).get('improvements', []))}")
    print("\nCases remplies dans le dossier :", list(final_state.keys()))