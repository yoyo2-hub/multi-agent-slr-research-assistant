import json
import uuid
from datetime import datetime
from pathlib import Path

from agents.improvement_agent import improve_research_idea
from database.db import get_connection, load_papers
from tests.sample_data import COMPARISON, GAPS, IDEA_PROFILE, PAPER_PROFILES, REVIEW

HISTORY_PATH = Path("data/runs_history.json")


def load_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_run(run: dict) -> dict:
    history = load_history()
    run.setdefault("run_id", uuid.uuid4().hex[:8])
    run.setdefault("created_at", datetime.now().strftime("%Y-%m-%d %H:%M"))
    history = [r for r in history if r.get("run_id") != run["run_id"]]
    history.insert(0, run)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(
        json.dumps(history[:25], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return run


def delete_run(run_id: str):
    history = [r for r in load_history() if r.get("run_id") != run_id]
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_sqlite_papers() -> list[dict]:
    if not Path("data/slr.sqlite").exists():
        return []
    conn = get_connection()
    try:
        return [p.model_dump() for p in load_papers(conn)]
    finally:
        conn.close()


def build_demo_run(run_live_agent7: bool = False) -> dict:
    """Construit une analyse de demonstration basee sur tests/sample_data.py."""
    if run_live_agent7:
        improvements = improve_research_idea(
            IDEA_PROFILE, GAPS, REVIEW, corpus_size=len(PAPER_PROFILES)
        ).model_dump()
    else:
        improvements = {
            "improvements": [
                {
                    "rank": 1,
                    "title": "Data-Driven Sensor Graph Construction",
                    "description": (
                        "Build the sensor adjacency graph from pairwise time-series correlations "
                        "before applying graph attention."
                    ),
                    "justification": "Addresses missing inter-sensor modeling in [P1] and unspecified graph construction.",
                    "expected_contribution": "Captures real inter-sensor dependencies without manual graph design.",
                    "evaluation_plan": "Compare learned graph vs random graph vs no-graph on AUC and F1.",
                    "addresses": ["G1", "R2"],
                    "supporting_papers": ["P1"],
                    "evidence": GAPS["research_gaps"][0]["evidence"],
                    "grounding": "evidence",
                    "relevance": "medium",
                    "feasibility": "high",
                    "novelty_potential": "medium",
                    "testability": "high",
                    "score": 10,
                },
                {
                    "rank": 2,
                    "title": "Industrial Few-Label Benchmark & Channel-Independent Baseline",
                    "description": (
                        "Release an industrial evaluation benchmark with scarce labels and compare "
                        "against a channel-independent autoencoder baseline."
                    ),
                    "justification": "Addresses lack of industrial cases in [P2] and reviewer baseline request.",
                    "expected_contribution": "Reproducible comparison quantifying the gain of graph attention.",
                    "evaluation_plan": "Benchmark F1, ROC-AUC and sensor attribution precision across deployments.",
                    "addresses": ["G2", "R1", "R5"],
                    "supporting_papers": ["P2"],
                    "evidence": GAPS["research_gaps"][1]["evidence"],
                    "grounding": "evidence",
                    "relevance": "medium",
                    "feasibility": "medium",
                    "novelty_potential": "medium",
                    "testability": "high",
                    "score": 9,
                },
            ],
            "improved_idea": (
                "We propose a graph-based contrastive anomaly detector that learns a data-driven "
                "sensor dependency graph from unlabeled industrial time series, evaluates against a "
                "channel-independent baseline, and releases a reproducible few-label industrial benchmark."
            ),
            "improved_research_questions": [
                "Does correlation-based graph construction improve anomaly detection over independent channels?",
                "How well does the detector generalize across industrial deployments with scarce labels?",
            ],
            "notes": ["Exemple charge depuis tests/sample_data.py."],
        }

    db_papers = load_sqlite_papers()
    selected = [p for p in db_papers if p.get("included", True)] or [
        {"paper_id": p["paper_id"], "title": p["problem"], "year": 2024, "included": True, "authors": []}
        for p in PAPER_PROFILES
    ]
    excluded = [p for p in db_papers if not p.get("included", True)]

    return {
        "run_id": "demo-001",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mode": "demo",
        "domain": "Computer Science / Industrial AI",
        "research_idea": IDEA_PROFILE["problem"],
        "idea_profile": IDEA_PROFILE,
        "search_results": {
            "search_queries": [
                {"purpose": "core", "text": "time series anomaly detection contrastive learning"},
                {"purpose": "method", "text": "graph attention multivariate sensor anomaly"},
            ],
            "selected_papers": selected,
            "excluded_papers": excluded,
            "search_summary": f"{len(selected)} article(s) retenu(s), {len(excluded)} exclu(s).",
        },
        "paper_profiles": PAPER_PROFILES,
        "comparison_results": COMPARISON,
        "research_gaps": GAPS,
        "critical_review": REVIEW,
        "improvements": improvements,
        "decisions": {},
    }