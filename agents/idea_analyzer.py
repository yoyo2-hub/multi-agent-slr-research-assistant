<<<<<<< HEAD
"""
agents/idea_analyzer.py - AGENT 1 : Research Idea Analyzer.

Role : transformer une idee de recherche ecrite en langage libre en une fiche structuree
(probleme, objectifs, methodes, concepts, questions, mots-cles, contributions attendues).
Cette fiche servira a l'Agent 2 pour construire ses requetes bibliographiques.

Entree  : analyze_research_idea(idea: str)
Sortie  : un dictionnaire (utilisable directement dans ResearchState["idea_profile"])
"""
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import get_llm


class IdeaProfile(BaseModel):
    """La fiche structuree d'une idee de recherche (le "contrat" de sortie de l'Agent 1)."""

    problem: str = Field(description="The research problem in 1-3 sentences.")
    objectives: List[str] = Field(description="2 to 5 concrete objectives of the work.")
    methods: List[str] = Field(description="Methods, techniques or tools mentioned or clearly implied by the idea.")
    concepts: List[str] = Field(description="Key scientific concepts needed to understand the idea.")
    research_questions: List[str] = Field(description="2 to 4 precise, answerable research questions.")
    keywords: List[str] = Field(
        description="6 to 10 English search keywords or short phrases for finding related papers."
    )
    expected_contributions: List[str] = Field(
        description="What the work could bring that is new. Phrase as potential contributions, not proven facts."
    )


SYSTEM_PROMPT = """You are an expert research assistant helping to analyse a research idea \
in Computer Science (AI, data science, cybersecurity).

Your task: read the research idea and fill in the structured profile.

Rules:
- Write EVERYTHING in English, even if the idea is written in another language. \
The literature we will search is in English.
- Stay faithful to the idea. Do NOT invent methods, datasets or results that the idea does not mention or clearly imply.
- If the idea is vague, stay general instead of guessing details.
- Keywords must be useful for searching scientific papers: precise technical terms, no generic words like 'research'.
- Expected contributions are potential contributions, never proven claims about novelty."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Research idea:\n{idea}"),
    ]
)


def analyze_research_idea(idea: str) -> dict:
    """Analyse une idee de recherche et renvoie sa fiche structuree (dictionnaire)."""
    if not idea or not idea.strip():
        raise ValueError("L'idee de recherche est vide.")
    chain = prompt | get_llm().with_structured_output(IdeaProfile)
    profile = chain.invoke({"idea": idea.strip()})
    return profile.model_dump()


if __name__ == "__main__":
    # Test independant de l'agent :  python -m agents.idea_analyzer
    import json

    example = (
        "Utiliser un agent RAG avec LangGraph pour detecter automatiquement des lacunes "
        "de recherche dans des articles de cybersecurite, avec des preuves tracables."
    )
    print(f"Idee : {example}\n")
    result = analyze_research_idea(example)
    print(json.dumps(result, indent=2, ensure_ascii=False))
=======

>>>>>>> origin/Kammoun
