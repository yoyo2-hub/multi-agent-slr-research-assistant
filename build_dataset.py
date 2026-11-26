"""
build_dataset.py - Construit le mini-corpus du RAG (projet SLR-Agent) depuis arXiv.

Usage (a la racine du projet SLR-Agent) :
    pip install requests
    python build_dataset.py

Resultat :
    data/pdfs/<arxiv_id>.pdf   -> les articles (pour le RAG)
    data/papers.json           -> les metadonnees (format "Paper" du plan)

Le script peut etre relance : les PDF deja telecharges sont ignores.
"""
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

API = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "SLR-Agent-student-project (academic use)"}
PAUSE = 3.0  # arXiv demande d'espacer les requetes d'environ 3 secondes
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
DATE = "submittedDate:[202001010000 TO 202612312359]"
PER_THEME = 8  # articles recuperes par theme

OUT_DIR = Path("data")
PDF_DIR = OUT_DIR / "pdfs"

# Articles fondateurs (agents + RAG). Les titres reels sont relus depuis arXiv,
# donc une erreur d'identifiant se verrait tout de suite dans papers.json.
SEEDS = {
    "2005.11401": "rag",     # RAG (Lewis et al.)
    "2312.10997": "rag",     # RAG survey
    "2310.11511": "rag",     # Self-RAG
    "2401.15884": "rag",     # Corrective RAG
    "2212.10496": "rag",     # HyDE
    "2004.04906": "rag",     # Dense Passage Retrieval
    "2307.03172": "rag",     # Lost in the Middle
    "2210.03629": "agents",  # ReAct
    "2303.11366": "agents",  # Reflexion
    "2302.04761": "agents",  # Toolformer
    "2308.11432": "agents",  # Survey on LLM-based agents
    "2309.07864": "agents",  # Rise and potential of LLM-based agents
}

# Un theme = une requete arXiv (IA, data science, cybersecurite, agents)
THEMES = {
    "agents": 'all:"LLM agents" AND cat:cs.AI',
    "rag": 'all:"retrieval-augmented generation" AND cat:cs.CL',
    "cyber_ml": 'all:"intrusion detection" AND all:"deep learning" AND cat:cs.CR',
    "cyber_llm": 'all:"large language models" AND all:"cyber threat intelligence" AND cat:cs.CR',
    "adversarial": 'all:"adversarial attacks" AND all:"machine learning" AND cat:cs.CR',
    "agent_security": 'all:"LLM agents" AND all:"security" AND cat:cs.CR',
    "data_science": 'all:"anomaly detection" AND cat:cs.LG',
}


def fetch_feed(params):
    r = requests.get(API, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    time.sleep(PAUSE)
    return ET.fromstring(r.content)


def clean(text):
    return " ".join((text or "").split())


def parse_entries(root, theme):
    papers = []
    for e in root.findall("a:entry", NS):
        id_url = e.findtext("a:id", "", NS)
        if "/abs/" not in id_url:  # entree d'erreur renvoyee par l'API
            continue
        arxiv_id = re.sub(r"v\d+$", "", id_url.split("/abs/")[-1])
        published = e.findtext("a:published", "", NS)
        papers.append(
            {
                "paper_id": f"arxiv:{arxiv_id}",
                "arxiv_id": arxiv_id,
                "title": clean(e.findtext("a:title", "", NS)),
                "abstract": clean(e.findtext("a:summary", "", NS)),
                "doi": e.findtext("x:doi", None, NS),
                "year": int(published[:4]) if published else None,
                "authors": [clean(a.findtext("a:name", "", NS)) for a in e.findall("a:author", NS)],
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "theme": theme,
                "pdf_path": None,
                "included": True,
            }
        )
    return papers


def download_pdf(arxiv_id):
    dest = PDF_DIR / (arxiv_id.replace("/", "_") + ".pdf")
    if dest.exists() and dest.stat().st_size > 10_000:
        return str(dest)
    r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", headers=HEADERS, timeout=120)
    time.sleep(PAUSE)
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        raise ValueError(f"PDF indisponible (HTTP {r.status_code})")
    dest.write_bytes(r.content)
    return str(dest)


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    papers = {}

    # 1) articles fondateurs
    print("Recuperation des articles fondateurs...")
    try:
        root = fetch_feed({"id_list": ",".join(SEEDS), "max_results": len(SEEDS)})
        for p in parse_entries(root, "seed"):
            p["theme"] = SEEDS.get(p["arxiv_id"], "seed")
            papers[p["arxiv_id"]] = p
    except Exception as exc:
        print(f"  ! echec : {exc}")

    # 2) un lot d'articles par theme
    for theme, query in THEMES.items():
        print(f"Theme '{theme}'...")
        params = {
            "search_query": f"({query}) AND {DATE}",
            "start": 0,
            "max_results": PER_THEME,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        try:
            for p in parse_entries(fetch_feed(params), theme):
                papers.setdefault(p["arxiv_id"], p)  # deduplication par identifiant
        except Exception as exc:
            print(f"  ! echec : {exc}")

    # 3) telechargement des PDF
    print(f"\nTelechargement de {len(papers)} PDF (environ {int(len(papers) * PAUSE / 60) + 1} min)...")
    for i, p in enumerate(papers.values(), 1):
        try:
            p["pdf_path"] = download_pdf(p["arxiv_id"])
            print(f"[{i}/{len(papers)}] OK  {p['title'][:70]}")
        except Exception as exc:
            print(f"[{i}/{len(papers)}] --  {p['title'][:70]} ({exc})")

    # 4) metadonnees
    (OUT_DIR / "papers.json").write_text(
        json.dumps(list(papers.values()), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = sum(1 for p in papers.values() if p["pdf_path"])
    print(f"\nTermine : {ok} PDF sur {len(papers)} articles -> data/papers.json")


if __name__ == "__main__":
    main()