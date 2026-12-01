
"""
graph/nodes.py - Les NODES du workflow : un node = un poste de la chaine de montage.

Un node est une simple fonction Python qui :
  1. lit dans le dossier (state) ce dont l'agent a besoin,
  2. appelle l'agent,
  3. renvoie UNIQUEMENT les cases du dossier qu'il met a jour.
"""
from agents.idea_analyzer import analyze_research_idea
from graph.state import ResearchState


def idea_analyzer_node(state: ResearchState) -> dict:
    """Node de l'Agent 1 : lit research_idea, ecrit idea_profile."""
    profile = analyze_research_idea(state["research_idea"])
    return {"idea_profile": profile}


# Les autres nodes seront ajoutes un par un, avec le meme modele :
#   literature_explorer_node, paper_analyzer_node, comparison_node,
#   gap_discovery_node, critical_reviewer_node, improvement_node