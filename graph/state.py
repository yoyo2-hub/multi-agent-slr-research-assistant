
"""
graph/state.py - L'ETAT PARTAGE du workflow : le "dossier" qui circule entre les agents.

Chaque agent lit ce dont il a besoin dans ce dossier, fait son travail,
puis y ecrit son resultat pour l'agent suivant.
"""
from typing import TypedDict


class ResearchState(TypedDict, total=False):
    research_idea: str      # l'idee de depart (ecrite par l'utilisateur)
    idea_profile: dict      # rempli par l'Agent 1 : la fiche structuree de l'idee
    search_results: dict    # Agent 2 : articles trouves, retenus, exclus
    paper_profiles: list    # Agent 3 : analyse de chaque article
    comparison_results: dict  # Agent 4 : comparaison idee / articles
    research_gaps: dict     # Agent 5 : lacunes candidates
    critical_review: dict   # Agent 6 : critique de l'idee
    improvements: dict      # Agent 7 : ameliorations proposees
    final_report: dict      # rapport final

    # Champs de controle du workflow (etape 6.4 : boucles de verification)
    verification_loops: int     # nombre de boucles deja effectuees depuis l'Agent 6
    verification_queries: list  # requetes demandees par l'Agent 6 pour completer la recherche