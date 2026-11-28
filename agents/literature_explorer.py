<<<<<<< HEAD
"""
agents/literature_explorer.py - AGENT 2 : Literature Explorer.

Role : a partir de la fiche de l'Agent 1, aller chercher des articles scientifiques.
Ce fichier se construit par etapes :
    ETAPE 2.1 (ici) : fabriquer les requetes de recherche.
    (a venir) APIs bibliographiques, deduplication, screening, RAG complementaire.

Entree  : generate_search_queries(idea_profile: dict)
Sortie  : une liste de dictionnaires {"text": "...", "purpose": "core|broader|synonym|method"}
"""
import re
from typing import List, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import get_llm

MAX_QUERIES = 8

# Tous les "tirets speciaux" que les LLM glissent parfois dans leurs textes.
# Une API de recherche ne les reconnait pas comme un tiret normal "-".
SPECIAL_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2212"


class SearchQuery(BaseModel):
    """Une requete de recherche, avec la raison pour laquelle on la lance."""

    text: str = Field(description="A short English search query of 2 to 6 words, no quotation marks.")
    purpose: Literal["core", "broader", "synonym", "method"] = Field(
        description=(
            "core = closest to the research idea; broader = wider topic around it; "
            "synonym = same meaning with other words; method = focused on a technique or tool."
        )
    )


class QueryPlan(BaseModel):
    """Le plan de recherche complet : la liste des requetes."""

    queries: List[SearchQuery] = Field(
        description="6 to 8 different search queries covering core, broader, synonym and method purposes."
    )


SYSTEM_PROMPT = """You are an expert librarian helping to search scientific literature \
(Computer Science: AI, data science, cybersecurity) for a research idea.

Your task: write search queries for bibliographic databases such as arXiv and OpenAlex.

Rules:
- Write EVERYTHING in English.
- Each query is SHORT: 2 to 6 words. Long sentences work badly in search engines.
- Cover different angles: at least 2 'core' queries, 2 'broader' queries, \
1 'synonym' query and 1 'method' query.
- Use only terms that appear in, or are clearly implied by, the profile. Do NOT invent tools or datasets.
- Do not write generic queries such as 'research' or 'machine learning' alone.
- Use the plain hyphen '-' and plain ASCII punctuation. No quotation marks."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Research idea profile:\n{profile_text}"),
    ]
)


def normalize_query(text: str) -> str:
    """Nettoie une requete : tirets speciaux -> '-', espaces propres, pas de guillemets."""
    for dash in SPECIAL_DASHES:
        text = text.replace(dash, "-")
    text = text.replace("\u00a0", " ").replace('"', "")
    return re.sub(r"\s+", " ", text).strip()


def _profile_to_text(profile: dict) -> str:
    """Transforme la fiche en texte lisible pour le LLM.

    On n'envoie PAS 'methods' : ce champ contient parfois des outils inventes par l'Agent 1,
    et on ne veut pas les propager dans les requetes.
    """

    def bullets(items):
        return "\n".join(f"- {item}" for item in items)

    return (
        f"Problem: {profile.get('problem', '')}\n\n"
        f"Keywords:\n{bullets(profile.get('keywords', []))}\n\n"
        f"Concepts:\n{bullets(profile.get('concepts', []))}\n\n"
        f"Research questions:\n{bullets(profile.get('research_questions', []))}"
    )


def generate_search_queries(idea_profile: dict) -> List[dict]:
    """Fabrique les requetes de recherche a partir de la fiche de l'Agent 1."""
    if not idea_profile or not idea_profile.get("keywords"):
        raise ValueError("La fiche de l'idee est vide ou n'a pas de mots-cles (lancer l'Agent 1 d'abord).")

    chain = prompt | get_llm().with_structured_output(QueryPlan)
    plan = chain.invoke({"profile_text": _profile_to_text(idea_profile)})

    queries, seen = [], set()
    for query in plan.queries:
        text = normalize_query(query.text)
        key = text.lower()
        if len(text) < 3 or key in seen:  # on ignore les requetes vides ou en double
            continue
        seen.add(key)
        queries.append({"text": text, "purpose": query.purpose})

    if not queries:  # filet de securite : si le LLM ne renvoie rien d'utile, on garde les mots-cles
        for keyword in idea_profile["keywords"][:MAX_QUERIES]:
            queries.append({"text": normalize_query(keyword), "purpose": "core"})

    return queries[:MAX_QUERIES]


if __name__ == "__main__":
    # Test independant :  python -m agents.literature_explorer
    # (fiche d'exemple copiee de la sortie de l'Agent 1 : pas besoin de relancer l'Agent 1)
    sample_profile = {
        "problem": (
            "Cybersecurity research grows so fast that scholars cannot manually find under-studied "
            "topics; existing literature review tools lack transparent, evidence-backed gap detection."
        ),
        "keywords": [
            "retrieval\u2011augmented generation",
            "LangGraph",
            "research gap detection",
            "cybersecurity literature mining",
            "evidence provenance",
            "LLM\u2011driven literature review",
        ],
        "concepts": [
            "Retrieval-Augmented Generation (RAG)",
            "Research gap detection",
            "Evidence provenance and traceability",
        ],
        "research_questions": [
            "How can a RAG agent discover research gaps in cybersecurity articles?",
            "How can identified gaps be linked to traceable evidence?",
        ],
    }

    # Mini-test du nettoyage (sans LLM) : le tiret special doit devenir un tiret normal.
    assert normalize_query("retrieval\u2011augmented  generation") == "retrieval-augmented generation"

    queries = generate_search_queries(sample_profile)
    print(f"{len(queries)} requetes generees :\n")
    for query in queries:
        print(f"  [{query['purpose']:<8}] {query['text']}")
=======

>>>>>>> origin/Kammoun
