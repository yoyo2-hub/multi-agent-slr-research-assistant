"""
agents/llm.py - Un seul endroit pour creer le modele de langage (LLM) : Groq.

Tous les agents appellent get_llm(). Pour changer de modele, on modifie
seulement le fichier .env, jamais le code des agents.

Contenu du fichier .env (a la racine du projet, jamais sur GitHub) :
    GROQ_API_KEY=votre_cle
    LLM_MODEL=llama-3.3-70b-versatile    # facultatif : un modele par defaut existe
"""
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_llm(temperature=0.0):
    """Renvoie le LLM Groq. temperature=0 : reponses stables et reproductibles."""
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY introuvable. Creez un fichier .env a la racine du projet "
            "avec la ligne :  GROQ_API_KEY=votre_cle"
        )
    return ChatGroq(model=os.getenv("LLM_MODEL") or DEFAULT_MODEL, temperature=temperature)