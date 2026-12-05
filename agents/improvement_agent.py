from agents.common import bracket_ids, format_idea, invoke_with_retries, unknown_bracket_ids
from graph.schemas import Evidence, Improvement, ImprovementResult, ImprovementsDraft
from llm import structured_llm

MAX_IMPROVEMENTS = 5
MAX_QUESTIONS = 3
MIN_PAPERS_FOR_NOVELTY = 5
MIN_PLAN_CHARS = 20
SCORE = {"low": 1, "medium": 2, "high": 3}
REVIEW_FIELDS = (
    ("weaknesses", "weakness"),
    ("methodological_issues", "methodological issue"),
    ("missing_evidence", "missing evidence"),
    ("novelty_risks", "novelty risk"),
    ("recommendations", "recommendation"),
)


def numbered_gaps(gaps):
    """{'G1': gap, 'G2': gap...} dans l'ordre de l'Agent 5."""
    return {f"G{i}": g for i, g in enumerate(gaps.get("research_gaps") or [], 1)}


def numbered_review_points(review):
    """{'R1': (catégorie, texte)...} pour les points de la critique de l'Agent 6."""
    points, n = {}, 0
    for field, label in REVIEW_FIELDS:
        for text in review.get(field) or []:
            n += 1
            points[f"R{n}"] = (label, text)
    return points


def format_gap_list(gap_map):
    if not gap_map:
        return "(no gap)"
    lines = []
    for gid, g in gap_map.items():
        papers = ", ".join(g.get("supporting_papers", [])) or "n/a"
        lines.append(f"{gid} ({g.get('type')}, confidence: {g.get('confidence')}, papers: {papers}): "
                     f"{g.get('description')}")
    return "\n".join(lines)


def format_review_points(points):
    if not points:
        return "(no review point)"
    return "\n".join(f"{rid} ({label}): {text}" for rid, (label, text) in points.items())


def build_prompt(idea_profile, review, gap_map, points):
    return f"""You are a research advisor. Turn identified gaps and reviewer critiques into concrete improvements of a research idea.

RESEARCH IDEA:
{format_idea(idea_profile)}

CANDIDATE GAPS (each has an ID; confidence was computed from verifiable evidence):
{format_gap_list(gap_map)}

REVIEWER POINTS (each has an ID):
{format_review_points(points)}

OVERALL FEASIBILITY (reviewer): {review.get('feasibility_level', 'unknown')}

Rules:
- Use ONLY the information above. Do not invent facts about the papers.
- Propose between 3 and {MAX_IMPROVEMENTS} improvements. They must be distinct variants, not the same idea reworded.
- Each improvement must list in "addresses" at least one gap ID (G1...) or reviewer point ID (R1...)
  from the lists above. Never invent an ID.
- Any statement that mentions a paper must cite it in square brackets, e.g. "[P1]".
  Do not write gap or reviewer point IDs in the text of the statements.
- "novelty_potential" is only a potential, never proven novelty. Never claim that nobody has done it.
- "feasibility_level": high only if it can be done with data and methods already mentioned above;
  low if it needs something that is missing or unconfirmed.
- "evaluation_plan": a concrete proposal: what is compared to what, on what kind of data,
  measured how. It is a proposal, not a result.
- "testability_level": how easily the improvement can be verified with such a plan.
- "improved_idea": two to four sentences integrating the best improvements. Add nothing else.
- "improved_research_questions": at most {MAX_QUESTIONS}, each answerable by an experiment.
- Write with a space between every two words.
"""


def relevance_of(valid_gaps):
    """Pertinence déduite des lacunes visées : calculée par le code, pas par le LLM."""
    backed = [g for g in valid_gaps if g.get("evidence")]
    if any(g.get("confidence") in ("medium", "high") for g in backed):
        return "high"
    if backed:
        return "medium"
    return "low"


def collect_evidence(valid_gaps):
    found = {}
    for g in valid_gaps:
        for ev in g.get("evidence", []):
            found.setdefault(ev["evidence_id"], Evidence(**ev))
    return list(found.values())


def known_ids(gap_map, points):
    """Identifiants que le texte a le droit de citer entre crochets."""
    known = set(gap_map) | set(points)
    for g in gap_map.values():
        known.update(g.get("supporting_papers", []))
        known.update(e["evidence_id"] for e in g.get("evidence", []))
    for _, text in points.values():
        known |= bracket_ids(text)
    return known


def improve_research_idea(idea_profile, gaps, review, corpus_size=None, llm=None):
    """Propose des pistes d'amélioration classées. corpus_size est facultatif."""
    gaps = gaps or {}
    review = review or {}

    if not idea_profile:
        return ImprovementResult(notes=["Improvement skipped: the research idea is empty."])

    gap_map = numbered_gaps(gaps)
    points = numbered_review_points(review)
    if not gap_map and not points:
        return ImprovementResult(
            notes=["Improvement skipped: no gap and no review point to build on."])

    llm = llm or structured_llm(ImprovementsDraft)
    draft = invoke_with_retries(llm, build_prompt(idea_profile, review, gap_map, points))

    notes = []
    small_corpus = corpus_size is not None and corpus_size < MIN_PAPERS_FOR_NOVELTY
    built = []

    for d in draft.improvements:
        asked = list(dict.fromkeys(d.addresses))
        valid = [i for i in asked if i in gap_map or i in points]
        unknown = [i for i in asked if i not in gap_map and i not in points]
        if unknown:
            notes.append(f"Ignored unknown source IDs {unknown} for: '{d.title[:60]}'")
        if not valid:
            notes.append(f"Dropped improvement without a valid source: '{d.title[:60]}'")
            continue

        valid_gaps = [gap_map[i] for i in valid if i in gap_map]
        evidence = collect_evidence(valid_gaps)
        supporting = sorted({p for g in valid_gaps for p in g.get("supporting_papers", [])})

        testability = d.testability_level
        if len(d.evaluation_plan.strip()) < MIN_PLAN_CHARS:
            testability = "low"
            notes.append(f"Testability set to 'low' (no usable evaluation plan): '{d.title[:60]}'")

        novelty = d.novelty_potential
        if small_corpus and novelty == "high":
            novelty = "medium"

        relevance = relevance_of(valid_gaps)
        score = sum(SCORE[x] for x in (relevance, d.feasibility_level, novelty, testability))

        built.append(Improvement(
            title=d.title, description=d.description, justification=d.justification,
            expected_contribution=d.expected_contribution, evaluation_plan=d.evaluation_plan,
            addresses=valid, supporting_papers=supporting, evidence=evidence,
            grounding="evidence" if evidence else "reviewer_only",
            relevance=relevance, feasibility=d.feasibility_level,
            novelty_potential=novelty, testability=testability, score=score,
        ))

    built.sort(key=lambda im: (im.score, SCORE[im.relevance], SCORE[im.feasibility]), reverse=True)
    if len(built) > MAX_IMPROVEMENTS:
        notes.append(f"Kept the {MAX_IMPROVEMENTS} best-ranked improvements out of {len(built)}.")
        built = built[:MAX_IMPROVEMENTS]
    for rank, im in enumerate(built, 1):
        im.rank = rank

    statements = [s for im in built for s in
                  (im.description, im.justification, im.expected_contribution, im.evaluation_plan)]
    statements += [draft.improved_idea] + draft.improved_research_questions
    unknown_cites = unknown_bracket_ids(statements, known_ids(gap_map, points))
    if unknown_cites:
        notes.append(f"Statements cite unknown IDs: {unknown_cites}")

    if small_corpus:
        notes.append(f"Only {corpus_size} paper(s) analyzed (fewer than {MIN_PAPERS_FOR_NOVELTY}): "
                     "novelty potential is capped at 'medium'.")
    if built and not any(im.grounding == "evidence" for im in built):
        notes.append("No improvement rests on an evidence-backed gap: all rely on reviewer judgment only.")
    if review.get("needs_more_evidence"):
        notes.append("The reviewer asked for more evidence: treat these improvements as provisional.")
    if not built:
        notes.append("No usable improvement was produced.")

    questions = draft.improved_research_questions
    if len(questions) > MAX_QUESTIONS:
        notes.append(f"Kept the first {MAX_QUESTIONS} research questions out of {len(questions)}.")
        questions = questions[:MAX_QUESTIONS]
    if built and not draft.improved_idea.strip():
        notes.append("The model returned no improved idea.")

    return ImprovementResult(
        improvements=built,
        improved_idea=draft.improved_idea.strip(),
        improved_research_questions=questions,
        notes=notes,
    )