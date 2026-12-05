import copy

from agents.improvement_agent import (build_prompt, improve_research_idea, numbered_gaps,
                                      numbered_review_points, relevance_of)
from graph.schemas import ImprovementDraft, ImprovementsDraft
from tests.sample_data import GAPS, IDEA_PROFILE, REVIEW

PLAN = "Compare the graph model with a channel-independent baseline on public datasets using F1."


class FakeLLM:
    def __init__(self, draft):
        self.draft = draft
        self.last_prompt = None

    def invoke(self, prompt):
        self.last_prompt = prompt
        return self.draft


def imp(title="Learned sensor graph", addresses=("G1",), feasibility="medium", novelty="medium",
        testability="medium", plan=PLAN, justification="P1 ignores sensor relations [P1]."):
    return ImprovementDraft(
        title=title, description="Compare fixed and learned graphs.", addresses=list(addresses),
        justification=justification, expected_contribution="Measure the benefit.",
        feasibility_level=feasibility, novelty_potential=novelty, testability_level=testability,
        evaluation_plan=plan)


def run(drafts, gaps=GAPS, review=REVIEW, corpus_size=10, idea="A better idea.", questions=None):
    draft = ImprovementsDraft(improvements=drafts, improved_idea=idea,
                              improved_research_questions=questions or ["Does it help?"])
    return improve_research_idea(IDEA_PROFILE, gaps, review, corpus_size=corpus_size, llm=FakeLLM(draft))


def test_numerotation_des_sources():
    assert list(numbered_gaps(GAPS)) == ["G1", "G2"]
    points = numbered_review_points(REVIEW)
    assert points["R1"] == ("weakness", REVIEW["weaknesses"][0])
    assert points["R2"][0] == "methodological issue"
    assert list(points) == ["R1", "R2", "R3", "R4", "R5"]


def test_sources_et_preuves_viennent_des_lacunes_pas_du_llm():
    result = run([imp(addresses=["G1", "G2"])])
    best = result.improvements[0]
    assert best.supporting_papers == ["P1", "P2"]
    assert [e.evidence_id for e in best.evidence] == ["E002", "E003"]
    assert "does not model inter-sensor relations" in best.evidence[0].text
    assert best.grounding == "evidence"


def test_pertinence_calculee_par_le_code():
    gaps = copy.deepcopy(GAPS)
    gaps["research_gaps"][0]["confidence"] = "medium"
    assert relevance_of([gaps["research_gaps"][0]]) == "high"
    assert relevance_of([GAPS["research_gaps"][0]]) == "medium"
    assert relevance_of([]) == "low"
    result = run([imp(addresses=["R1"])])
    assert result.improvements[0].relevance == "low"
    assert result.improvements[0].grounding == "reviewer_only"
    assert result.improvements[0].evidence == []


def test_id_inconnu_et_piste_sans_source_valide():
    result = run([imp("Invented", addresses=["G9"]), imp("Mixed", addresses=["G1", "R99"])])
    assert [i.title for i in result.improvements] == ["Mixed"]
    assert result.improvements[0].addresses == ["G1"]
    assert any("Dropped improvement" in n and "Invented" in n for n in result.notes)
    assert any("R99" in n for n in result.notes)


def test_classement_par_score():
    weak = imp("Weak", addresses=["R1"], feasibility="low", novelty="low", testability="low")
    strong = imp("Strong", addresses=["G1"], feasibility="high", novelty="medium", testability="high")
    result = run([weak, strong])
    assert [i.title for i in result.improvements] == ["Strong", "Weak"]
    assert [i.rank for i in result.improvements] == [1, 2]
    assert result.improvements[0].score == 2 + 3 + 2 + 3     # pertinence, faisabilité, nouveauté, testabilité
    assert result.improvements[1].score == 1 + 1 + 1 + 1


def test_plan_vide_force_testabilite_basse():
    result = run([imp(plan="TBD", testability="high")])
    assert result.improvements[0].testability == "low"
    assert any("evaluation plan" in n for n in result.notes)


def test_petit_corpus_plafonne_la_nouveaute():
    result = run([imp(novelty="high")], corpus_size=2)
    assert result.improvements[0].novelty_potential == "medium"
    assert any("capped at 'medium'" in n for n in result.notes)
    result = run([imp(novelty="high")], corpus_size=10)
    assert result.improvements[0].novelty_potential == "high"


def test_citation_inconnue_signalee_mais_ids_de_sources_autorises():
    ok = imp(addresses=["G1"], justification="P1 [P1] and gap [G1] are consistent.")
    bad = imp("Bad", addresses=["G1"], justification="Claims about [P9].")
    result = run([ok, bad])
    note = next(n for n in result.notes if "unknown IDs" in n)
    assert "P9" in note and "G1" not in note and "P1" not in note


def test_limites_du_nombre_de_pistes_et_de_questions():
    drafts = [imp(f"Idea {i}", addresses=["G1"]) for i in range(7)]
    result = run(drafts, questions=["a?", "b?", "c?", "d?"])
    assert len(result.improvements) == 5
    assert len(result.improved_research_questions) == 3
    assert any("5 best-ranked" in n for n in result.notes)
    assert any("research questions" in n for n in result.notes)


def test_notes_de_prudence():
    result = run([imp(addresses=["R1"])], corpus_size=10)
    assert any("reviewer judgment only" in n for n in result.notes)
    assert any("provisional" in n for n in result.notes)       # REVIEW demande plus de preuves


def test_rien_a_ameliorer_pas_d_appel_llm():
    llm = FakeLLM(ImprovementsDraft())
    result = improve_research_idea(IDEA_PROFILE, {}, {}, llm=llm)
    assert llm.last_prompt is None and result.improvements == [] and result.notes
    result = improve_research_idea({}, GAPS, REVIEW, llm=llm)
    assert llm.last_prompt is None and result.notes


def test_prompt_contient_sources_et_regles():
    llm = FakeLLM(ImprovementsDraft())
    improve_research_idea(IDEA_PROFILE, GAPS, REVIEW, llm=llm)
    p = llm.last_prompt
    assert "G1 (methodological, confidence: low, papers: P1)" in p
    assert "R1 (weakness)" in p
    assert "Never invent an ID" in p
    assert "never proven novelty" in p
    assert "Do not write gap or reviewer point IDs" in p
    assert "OVERALL FEASIBILITY (reviewer): medium" in p