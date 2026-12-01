from agents.common import (bracket_ids, format_comparison, format_gaps, format_idea,
                           format_papers, resolve_evidence, unknown_bracket_ids)
from tests.sample_data import GAPS, IDEA_PROFILE, PAPER_PROFILES


def test_resolve_evidence_trouve_les_vraies_preuves():
    found, unknown = resolve_evidence(["E001", "E003"], PAPER_PROFILES)
    assert [e.evidence_id for e in found] == ["E001", "E003"]
    assert found[1].paper_id == "P2"
    assert unknown == []


def test_resolve_evidence_ignore_inventes_et_doublons():
    found, unknown = resolve_evidence(["E001", "E999", "E001"], PAPER_PROFILES)
    assert [e.evidence_id for e in found] == ["E001"]
    assert unknown == ["E999"]


def test_format_papers_affiche_les_ids_de_preuves():
    text = format_papers(PAPER_PROFILES)
    assert "PAPER P1" in text
    assert "[E002]" in text


def test_format_papers_tronque_les_preuves_longues():
    profiles = [{"paper_id": "P9", "evidence": [
        {"evidence_id": "E900", "paper_id": "P9", "text": "x" * 1000}]}]
    assert "x" * 301 not in format_papers(profiles, max_evidence_chars=300)


def test_format_idea():
    assert "- keywords: time series anomaly detection; contrastive learning; graph attention" in format_idea(IDEA_PROFILE)

def test_format_comparison():
    text = format_comparison({"similarities": ["A [P1]"], "differences": [], "redundancy_risks": ["B [P2]"]})
    assert "similarities:" in text and "  - A [P1]" in text
    assert "differences" not in text
    assert format_comparison({}) == "(empty comparison)"


def test_format_gaps():
    text = format_gaps(GAPS)
    assert "(methodological) P1 does not model inter-sensor dependencies." in text
    assert "confidence: low" in text
    assert format_gaps({}) == "(no evidence-backed gap)"


def test_bracket_helpers():
    assert bracket_ids("A [P1, P2] and [E001]") == {"P1", "P2", "E001"}
    assert unknown_bracket_ids(["x [P1, P9]", "y [E001]"], {"P1", "E001"}) == ["P9"]
