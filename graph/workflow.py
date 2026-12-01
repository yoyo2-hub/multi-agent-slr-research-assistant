
"""
graph/workflow.py - Construit le GRAPHE : le plan de la chaine de montage.

Version de depart : un seul poste (l'Agent 1). On ajoutera les autres un par un.
"""
from langgraph.graph import END, START, StateGraph

from graph.nodes import idea_analyzer_node
from graph.state import ResearchState

builder = StateGraph(ResearchState)

# 1) Les postes de travail (nodes)
builder.add_node("idea_analyzer", idea_analyzer_node)

# 2) Les fleches entre les postes (edges)
builder.add_edge(START, "idea_analyzer")
builder.add_edge("idea_analyzer", END)

# 3) On "ferme" le plan : le graphe est pret a etre execute
workflow = builder.compile()


if __name__ == "__main__":
    # Test : python -m graph.workflow
    import json

    idea = (
        "Utiliser un agent RAG avec LangGraph pour detecter automatiquement des lacunes "
        "de recherche dans des articles de cybersecurite, avec des preuves tracables."
    )
    print(f"Idee de depart : {idea}\n")

    final_state = workflow.invoke({"research_idea": idea})

    print("Cases remplies dans le dossier :", list(final_state.keys()))
    print("\nContenu de idea_profile (rempli par l'Agent 1) :")
    print(json.dumps(final_state["idea_profile"], indent=2, ensure_ascii=False))