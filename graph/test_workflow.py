"""Tests du workflow LangGraph : aucun appel reseau, aucun LLM (les agents sont remplaces par des faux)."""
from types import SimpleNamespace

import pytest

from langgraph.checkpoint.memory import MemorySaver

import graph.nodes as nodes
from agents.common import format_papers, resolve_evidence
from graph.schemas import Evidence, Paper
from graph.workflow import build_workflow, workflow

NODE_ORDER = [
    "idea_analyzer", "literature_explorer", "paper_analyzer", "comparison",
    "gap_discovery", "critical_reviewer", "improvement",
]


class Box:
    """Imite un objet Pydantic : les nodes appellent .model_dump() dessus."""

    def __init__(self, data):
        self.data = data

    def model_dump(self):
        return self.data


class FakeConnection:
    def close(self):
        pass


@pytest.fixture
def fake_agents(monkeypatch):
    """Remplace les 7 agents et la base de donnees ; note l'ordre des appels dans `calls`."""
    calls = []
    papers = [
        Paper(paper_id="W1", title="Paper one", abstract="About graphs.", included=True),
        Paper(paper_id="W2", title="Paper two", abstract="About trees.", included=False),
    ]

    def fake_idea(idea):
        calls.append("idea_analyzer")
        return {"problem": "P", "keywords": ["k"]}

    def fake_queries(profile):
        calls.append("literature_explorer")
        return [{"text": "graph detection", "purpose": "core"}]

    def fake_rag(selected):
        calls.append("paper_analyzer")
        return {}

    def fake_compare(idea, profiles):
        calls.append("comparison")
        return Box({"similarities": ["s"]})

    def fake_gaps(comparison, profiles):
        calls.append("gap_discovery")
        return Box({"research_gaps": [{"description": "g"}]})

    def fake_review(idea, comparison, gaps, corpus_size=None):
        calls.append("critical_reviewer")
        return Box({"feasibility_level": "medium", "corpus_size": corpus_size})

    def fake_improve(idea, gaps, review, corpus_size=None):
        calls.append("improvement")
        return Box({"improvements": [{"title": "t"}]})

    monkeypatch.setattr(nodes, "analyze_research_idea", fake_idea)
    monkeypatch.setattr(nodes, "generate_search_queries", fake_queries)
    monkeypatch.setattr(nodes, "_analyze_with_rag", fake_rag)
    monkeypatch.setattr(nodes, "compare_research_idea", fake_compare)
    monkeypatch.setattr(nodes, "discover_research_gaps", fake_gaps)
    monkeypatch.setattr(nodes, "review_research_idea", fake_review)
    monkeypatch.setattr(nodes, "improve_research_idea", fake_improve)
    monkeypatch.setattr(nodes, "get_connection", lambda: FakeConnection())
    monkeypatch.setattr(nodes, "load_papers", lambda connection: papers)
    return calls


def test_le_graphe_execute_les_7_agents_dans_l_ordre_du_plan(fake_agents):
    final_state = workflow.invoke({"research_idea": "my idea"})

    assert fake_agents == NODE_ORDER
    assert set(final_state) == {
        "research_idea", "idea_profile", "search_results", "paper_profiles",
        "comparison_results", "research_gaps", "critical_review", "improvements",
    }
    assert "final_report" not in final_state  # pas de node pour cette case dans le plan


def test_search_results_contient_les_cinq_sorties_de_l_agent_2(fake_agents):
    final_state = workflow.invoke({"research_idea": "my idea"})
    search = final_state["search_results"]

    assert set(search) == {"search_queries", "retrieved_papers", "selected_papers",
                           "excluded_papers", "search_summary"}
    assert [p["paper_id"] for p in search["selected_papers"]] == ["W1"]
    assert [p["paper_id"] for p in search["excluded_papers"]] == ["W2"]
    assert len(search["retrieved_papers"]) == 2


def test_les_agents_6_et_7_recoivent_la_taille_du_corpus(fake_agents):
    final_state = workflow.invoke({"research_idea": "my idea"})
    assert final_state["critical_review"]["corpus_size"] == 1  # 1 seul article retenu


def test_chaque_node_ne_renvoie_que_ses_cases(fake_agents):
    state = {
        "research_idea": "idea", "idea_profile": {"problem": "P"},
        "search_results": {"selected_papers": []}, "paper_profiles": [],
        "comparison_results": {}, "research_gaps": {}, "critical_review": {},
    }
    assert set(nodes.idea_analyzer_node(state)) == {"idea_profile"}
    assert set(nodes.literature_explorer_node(state, {})) == {"search_results"}
    assert set(nodes.paper_analyzer_node(state, {})) == {"paper_profiles"}
    assert set(nodes.comparison_node(state)) == {"comparison_results"}
    assert set(nodes.gap_discovery_node(state)) == {"research_gaps"}
    assert set(nodes.critical_reviewer_node(state)) == {"critical_review"}
    assert set(nodes.improvement_node(state)) == {"improvements"}


def test_recherche_en_ligne_seulement_si_demandee(fake_agents, monkeypatch):
    seen = []

    def fake_collection(queries, year_min=None, max_per_query=30):
        seen.append(("collection", queries, year_min, max_per_query))
        return {"trouves": 3, "uniques": 2, "total_en_base": 7}

    def fake_screening(year_min=None, limit=None, delay=1.0):
        seen.append(("screening", year_min, limit))

    monkeypatch.setattr(nodes, "run_collection", fake_collection)
    monkeypatch.setattr(nodes, "run_screening", fake_screening)
    state = {"idea_profile": {"keywords": ["k"]}}

    nodes.literature_explorer_node(state, {})  # reglages par defaut : pas de recherche en ligne
    assert seen == []

    config = {"configurable": {"run_live_search": True, "year_min": 2022, "max_per_query": 4, "screen_limit": 6}}
    result = nodes.literature_explorer_node(state, config)
    assert seen == [("collection", ["graph detection"], 2022, 4), ("screening", 2022, 6)]
    assert "3 trouves" in result["search_results"]["search_summary"]


def test_max_papers_limite_le_nombre_d_articles_analyses(fake_agents):
    selected = [{"paper_id": f"W{i}", "title": f"T{i}", "abstract": "a"} for i in range(1, 8)]
    state = {"search_results": {"selected_papers": selected}}

    default = nodes.paper_analyzer_node(state, {})["paper_profiles"]
    limited = nodes.paper_analyzer_node(state, {"configurable": {"max_papers": 2}})["paper_profiles"]
    assert len(default) == 5
    assert [p["paper_id"] for p in limited] == ["W1", "W2"]


# --- Agent 3 -> Agents 4 a 7 : le format des fiches -------------------------------------------

AGENT3_RESULT = {  # forme exacte renvoyee par agents.paper_analyzer.analyze_paper
    "paper_id": "arxiv:2307.03172",
    "title": "Lost in the Middle",
    "problem": {"text": "Models miss information in the middle.", "evidence_ids": ["E002"]},
    "method": {"text": "Multi-document QA with moved answers.", "evidence_ids": ["E002", "E006"]},
    "contributions": [{"text": "Analysis of context use.", "evidence_ids": ["E003"]}],
    "datasets": [{"text": "NaturalQuestions-Open", "evidence_ids": ["E006"]}],
    "metrics": [{"text": "Accuracy", "evidence_ids": ["E006"]}],
    "results": [{"text": "Position changes accuracy.", "evidence_ids": ["E002"]}],
    "limitations": [],
    "future_work": [{"text": "Explore other decoding.", "evidence_ids": ["E010"]}],
    "evidence": ["E002", "E003", "E006", "E010", "E404"],  # E404 : absente du carnet
    "removed_unsupported": 0,
}


class FakeStore:
    def __init__(self):
        self.items = {
            eid: SimpleNamespace(evidence_id=eid, paper_id="arxiv:2307.03172", text=f"text of {eid}",
                                 doi=None, section="fulltext", page=3, retrieval_score=0.8)
            for eid in ("E002", "E003", "E006", "E010")
        }

    def get(self, evidence_id):
        return self.items.get(evidence_id)


def test_la_fiche_de_l_agent_3_est_lisible_par_les_agents_4_a_7():
    profile = nodes.to_paper_profile(AGENT3_RESULT, FakeStore())

    assert profile["problem"] == "Models miss information in the middle."
    assert profile["contributions"] == ["Analysis of context use."]
    assert [e["evidence_id"] for e in profile["evidence"]] == ["E002", "E003", "E006", "E010"]  # E404 ignoree

    # Le vrai code des Agents 4 a 7 doit pouvoir lire cette fiche sans erreur.
    prompt_text = format_papers([profile])
    assert "[E002]" in prompt_text and "Analysis of context use." in prompt_text
    for ev in profile["evidence"]:
        Evidence(**ev)  # respecte le schema attendu
    found, unknown = resolve_evidence(["E003", "E999"], [profile])
    assert [e.evidence_id for e in found] == ["E003"] and unknown == ["E999"]


def test_l_ancien_format_de_l_agent_3_faisait_planter_l_agent_4():
    """Garde-fou : prouve pourquoi to_paper_profile est necessaire."""
    with pytest.raises(TypeError):
        format_papers([AGENT3_RESULT])


def test_plan_b_resume_quand_le_rag_est_indisponible(monkeypatch):
    def broken_rag(selected):
        raise FileNotFoundError("data/chunks.json")

    monkeypatch.setattr(nodes, "_analyze_with_rag", broken_rag)
    selected = [{"paper_id": "W1", "title": "T1", "abstract": "Abstract one."},
                {"paper_id": "W2", "title": "T2", "abstract": ""}]

    profiles = nodes.paper_analyzer_node({"search_results": {"selected_papers": selected}}, {})["paper_profiles"]

    assert [p["paper_id"] for p in profiles] == ["W1", "W2"]
    assert profiles[0]["evidence"][0]["evidence_id"] == "A001"   # 'A' : jamais confondu avec E001 du RAG
    assert profiles[1]["evidence"][0]["text"] == "T2"            # pas de resume : on garde le titre
    format_papers(profiles)                                      # lisible par les agents suivants


def test_melange_rag_et_plan_b_garde_l_ordre_des_articles(monkeypatch):
    rag_profile = {"paper_id": "W2", "problem": "from rag", "method": "m", "contributions": [],
                   "limitations": [], "future_work": [], "evidence": []}
    monkeypatch.setattr(nodes, "_analyze_with_rag", lambda selected: {"W2": rag_profile})
    selected = [{"paper_id": "W1", "title": "T1", "abstract": "a"},
                {"paper_id": "W2", "title": "T2", "abstract": "b"}]

    profiles = nodes.paper_analyzer_node({"search_results": {"selected_papers": selected}}, {})["paper_profiles"]

    assert [p["paper_id"] for p in profiles] == ["W1", "W2"]
    assert profiles[0]["problem"] == "T1"          # plan B
    assert profiles[1]["problem"] == "from rag"    # vraie analyse


# --- Etape 6.4 : boucles de verification, routage conditionnel et HITL -----------------------

def test_boucle_verification_nouvelle_recherche_depuis_agent_6(fake_agents, monkeypatch):
    """Agent 6 demande 'search_more_literature' -> repasse par Agent 2 puis s'arrete au plafond."""
    review_calls = []

    def review_with_search_request(idea, comparison, gaps, corpus_size=None):
        fake_agents.append("critical_reviewer")
        review_calls.append(len(review_calls) + 1)
        if len(review_calls) == 1:
            return Box({
                "feasibility_level": "medium",
                "verification_requests": [
                    {"kind": "search_more_literature", "reason": "Need more RAG papers", "query": "rag cybersecurity"}
                ],
            })
        return Box({"feasibility_level": "medium", "verification_requests": []})

    monkeypatch.setattr(nodes, "review_research_idea", review_with_search_request)
    final_state = workflow.invoke({"research_idea": "my idea"})

    assert len(review_calls) == 2
    assert final_state["verification_loops"] == 1
    # Au 2e passage, literature_explorer reutilise directement verification_queries sans rappeler generate_search_queries
    assert fake_agents == NODE_ORDER[:6] + [
        "paper_analyzer", "comparison", "gap_discovery", "critical_reviewer", "improvement"
    ]
    assert final_state["search_results"]["search_queries"] == [
        {"text": "rag cybersecurity", "purpose": "verification"}
    ]


def test_boucle_verification_preuves_depuis_agent_6(fake_agents, monkeypatch):
    """Agent 6 demande 'check_evidence' -> repasse directement par Agent 3 (sans Agent 2)."""
    review_calls = []

    def review_with_evidence_check(idea, comparison, gaps, corpus_size=None):
        fake_agents.append("critical_reviewer")
        review_calls.append(len(review_calls) + 1)
        return Box({
            "feasibility_level": "low",
            "verification_requests": [
                {"kind": "check_evidence", "reason": "Verify dataset claim", "query": None}
            ],
        })

    monkeypatch.setattr(nodes, "review_research_idea", review_with_evidence_check)
    final_state = workflow.invoke(
        {"research_idea": "my idea"},
        config={"configurable": {"max_verification_loops": 1}},
    )

    # Meme si l'Agent 6 redemande une verification au 2e passage, le plafond=1 arrete la boucle
    assert len(review_calls) == 2
    assert final_state["verification_loops"] == 1
    assert fake_agents == NODE_ORDER[:6] + [
        "paper_analyzer", "comparison", "gap_discovery", "critical_reviewer", "improvement"
    ]


def test_validation_humaine_interrompt_et_reprend_avec_checkpointer(fake_agents):
    """Avec MemorySaver + interrupt_before, le graphe s'arrete avant improvement puis reprend."""
    hitl_graph = build_workflow(checkpointer=MemorySaver(), interrupt_before=["improvement"])
    config = {"configurable": {"thread_id": "test-hitl-1"}}

    paused = hitl_graph.invoke({"research_idea": "my idea"}, config=config)
    assert "improvements" not in paused
    assert hitl_graph.get_state(config).next == ("improvement",)

    resumed = hitl_graph.invoke(None, config=config)
    assert "improvements" in resumed
    assert hitl_graph.get_state(config).next == ()