from datetime import datetime


def build_markdown_report(run: dict) -> str:
    idea_profile = run.get("idea_profile") or {}
    search = run.get("search_results") or {}
    comp = run.get("comparison_results") or {}
    gaps = (run.get("research_gaps") or {}).get("research_gaps") or []
    review = run.get("critical_review") or {}
    impr = run.get("improvements") or {}
    decisions = run.get("decisions") or {}

    lines = [
        "# Rapport SLR-Agent",
        "",
        f"- **Date** : {run.get('created_at', datetime.now().strftime('%Y-%m-%d %H:%M'))}",
        f"- **Domaine** : {run.get('domain') or 'Non précisé'}",
        f"- **Mode** : {run.get('mode', 'standard')}",
        "",
        "## 1. Idée initiale et structuration",
        f"**Idée brute :** {run.get('research_idea', '')}",
        "",
        f"- **Problème :** {idea_profile.get('problem', '')}",
        f"- **Objectifs :** {', '.join(idea_profile.get('objectives') or [])}",
        f"- **Méthodes :** {', '.join(idea_profile.get('methods') or [])}",
        f"- **Mots-clés :** {', '.join(idea_profile.get('keywords') or [])}",
        "",
        "## 2. Protocole de recherche et publications",
        search.get("search_summary", ""),
        "",
    ]

    for q in search.get("search_queries") or []:
        lines.append(f"- Requête `[{q.get('purpose', 'query')}]` : {q.get('text', '')}")

    lines.append("")
    lines.append(f"### Articles sélectionnés ({len(search.get('selected_papers') or [])})")
    for p in (search.get("selected_papers") or [])[:30]:
        lines.append(f"- **{p.get('paper_id')}** — {p.get('title')} ({p.get('year') or 'n/a'})")

    lines.extend(["", "## 3. Comparaison avec l'état de l'art"])
    for key, label in [
        ("similarities", "Similarités"),
        ("differences", "Différences"),
        ("potentially_distinct_elements", "Éléments distinctifs potentiels"),
        ("redundancy_risks", "Risques de redondance"),
    ]:
        items = comp.get(key) or []
        if items:
            lines.append(f"### {label}")
            lines.extend(f"- {item}" for item in items)

    lines.extend(["", "## 4. Lacunes identifiées et preuves"])
    for i, g in enumerate(gaps, 1):
        lines.append(
            f"### Lacune {i} ({g.get('type')}, confiance : {g.get('confidence')})"
        )
        lines.append(g.get("description", ""))
        for ev in g.get("evidence") or []:
            lines.append(
                f"> **[{ev.get('evidence_id')}]** ({ev.get('paper_id')}, {ev.get('section') or 'n/a'}) : "
                f"{ev.get('text', '')}"
            )

    lines.extend(["", "## 5. Critique de l'idée initiale"])
    lines.append(
        f"- **Faisabilité ({review.get('feasibility_level', 'n/a')})** : {review.get('feasibility', '')}"
    )
    for key, label in [
        ("strengths", "Points forts"),
        ("weaknesses", "Faiblesses"),
        ("methodological_issues", "Problèmes méthodologiques"),
        ("novelty_risks", "Risques de nouveauté"),
        ("recommendations", "Recommandations"),
    ]:
        items = review.get(key) or []
        if items:
            lines.append(f"### {label}")
            lines.extend(f"- {item}" for item in items)

    lines.extend(["", "## 6. Améliorations proposées et décisions"])
    for item in impr.get("improvements") or []:
        status = decisions.get(str(item.get("rank")), "pending")
        lines.extend([
            f"### #{item.get('rank')} — {item.get('title')} [{status.upper()}]",
            f"- **Score** : {item.get('score')} | **Pertinence** : {item.get('relevance')} | "
            f"**Faisabilité** : {item.get('feasibility')} | **Nouveauté** : {item.get('novelty_potential')}",
            f"- **Description** : {item.get('description')}",
            f"- **Plan d'évaluation** : {item.get('evaluation_plan')}",
        ])

    if impr.get("improved_idea"):
        lines.extend(["", "## 7. Idée révisée", impr["improved_idea"]])
    if impr.get("improved_research_questions"):
        lines.extend(["", "### Nouvelles questions de recherche"])
        lines.extend(f"- {q}" for q in impr["improved_research_questions"])

    return "\n".join(lines)


def build_pdf_bytes(markdown_text: str) -> bytes | None:
    """Genere un PDF simple via PyMuPDF (fitz) si installe, sinon None."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None

    doc = fitz.open()
    page = doc.new_page()
    margin = 48
    y = margin
    max_y = page.rect.height - margin
    width = page.rect.width - 2 * margin

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            y += 8
            continue
        fontsize = 14 if line.startswith("# ") else 11.5 if line.startswith("##") else 9.5
        clean = line.lstrip("#> ").replace("**", "")
        rect = fitz.Rect(margin, y, margin + width, max_y)
        written = page.insert_textbox(rect, clean, fontsize=fontsize, fontname="helv")
        # approx height consumed
        approx_lines = max(1, (len(clean) // 85) + 1)
        y += approx_lines * (fontsize * 1.35) + 3
        if y > max_y - 30 or written < 0:
            page = doc.new_page()
            y = margin

    return doc.tobytes()