import textwrap
from datetime import datetime


def _clean_list(items) -> list[str]:
    return [str(x).strip() for x in (items or []) if str(x).strip()]


def build_markdown_report(run: dict) -> str:
    idea_profile = run.get("idea_profile") or {}
    search = run.get("search_results") or {}
    paper_profiles = run.get("paper_profiles") or []
    selected_papers = search.get("selected_papers") or []
    comp = run.get("comparison_results") or {}
    gaps = (run.get("research_gaps") or {}).get("research_gaps") or []
    review = run.get("critical_review") or {}
    impr = run.get("improvements") or {}
    decisions = run.get("decisions") or {}

    improvements = impr.get("improvements") or []
    accepted = [i for i in improvements if decisions.get(str(i.get("rank"))) == "accepted"]
    rejected = [i for i in improvements if decisions.get(str(i.get("rank"))) == "rejected"]

    # Index rapide des fiches d'articles par ID
    profile_by_id = {p.get("paper_id"): p for p in paper_profiles if p.get("paper_id")}

    lines = [
        "# Rapport Final — SLR-Agent",
        "",
        f"- **Date** : {run.get('created_at', datetime.now().strftime('%Y-%m-%d %H:%M'))}",
        f"- **Domaine** : {run.get('domain') or 'Non précisé'}",
        f"- **Mode d'analyse** : {run.get('mode', 'standard')}",
        "",
        "---",
        "",
        "## 1. Idée initiale",
        "",
        f"> {run.get('research_idea') or idea_profile.get('problem') or 'Non renseignée.'}",
        "",
        f"- **Problème formulé** : {idea_profile.get('problem') or 'Non précisé'}",
    ]

    if idea_profile.get("objectives"):
        lines.append("- **Objectifs** :")
        lines.extend(f"  - {o}" for o in _clean_list(idea_profile.get("objectives")))
    if idea_profile.get("methods"):
        lines.append("- **Méthodes envisagées** :")
        lines.extend(f"  - {m}" for m in _clean_list(idea_profile.get("methods")))
    if idea_profile.get("research_questions"):
        lines.append("- **Questions de recherche initiales** :")
        lines.extend(f"  - {q}" for q in _clean_list(idea_profile.get("research_questions")))
    if idea_profile.get("keywords"):
        lines.append(f"- **Mots-clés** : {', '.join(_clean_list(idea_profile.get('keywords')))}")

    # ------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 2. Recherches similaires existantes",
        "",
        f"**Corpus analysé** : {len(selected_papers)} article(s) retenu(s), "
        f"{len(paper_profiles)} fiche(s) détaillée(s).",
        "",
    ])

    if selected_papers:
        lines.append("### Travaux identifiés")
        for p in selected_papers[:20]:
            pid = p.get("paper_id", "?")
            title = p.get("title") or (profile_by_id.get(pid) or {}).get("problem") or "Sans titre"
            year = p.get("year") or "n/a"
            doi = f" · DOI: `{p['doi']}`" if p.get("doi") else ""
            lines.append(f"- **[{pid}]** {title} ({year}){doi}")
            pp = profile_by_id.get(pid)
            if pp and pp.get("method"):
                lines.append(f"  - *Approche* : {pp['method']}")
        lines.append("")

    similarities = _clean_list(comp.get("similarities"))
    existing_contrib = _clean_list(comp.get("existing_contributions"))
    redundancy = _clean_list(comp.get("redundancy_risks"))

    if similarities:
        lines.append("### Points communs avec votre idée")
        lines.extend(f"- {s}" for s in similarities)
        lines.append("")
    if existing_contrib:
        lines.append("### Contributions déjà existantes")
        lines.extend(f"- {c}" for c in existing_contrib)
        lines.append("")
    if redundancy:
        lines.append("### Risques de redondance")
        lines.extend(f"- {r}" for r in redundancy)
        lines.append("")

    # ------------------------------------------------------------------
    lines.extend([
        "---",
        "",
        "## 3. Lacunes identifiées",
        "",
    ])

    if not gaps:
        lines.append("Aucune lacune validée n'a été extraite.")
    else:
        for idx, g in enumerate(gaps, 1):
            papers_str = ", ".join(g.get("supporting_papers") or []) or "n/a"
            lines.extend([
                f"### Lacune {idx} — `{g.get('type', 'general')}` (confiance : **{g.get('confidence', 'low')}**)",
                f"{g.get('description', '')}",
                f"- **Articles concernés** : {papers_str}",
            ])
            for ev in g.get("evidence") or []:
                lines.append(
                    f"  > **[{ev.get('evidence_id', '?')}]** ({ev.get('paper_id', '?')}, "
                    f"{ev.get('section') or 'n/a'}) : « {ev.get('text', '')} »"
                )
            lines.append("")

    # ------------------------------------------------------------------
    lines.extend([
        "---",
        "",
        "## 4. Nouveauté dans l'idée",
        "",
    ])

    distinct = _clean_list(comp.get("potentially_distinct_elements"))
    differences = _clean_list(comp.get("differences"))
    strengths = _clean_list(review.get("strengths"))
    novelty_risks = _clean_list(review.get("novelty_risks"))

    if distinct or differences:
        lines.append("### Ce qui différencie votre idée de l'existant")
        lines.extend(f"- {d}" for d in distinct)
        for diff in differences:
            if diff not in distinct:
                lines.append(f"- {diff}")
        lines.append("")

    if strengths:
        lines.append("### Points forts scientifiques relevés")
        lines.extend(f"- {s}" for s in strengths)
        lines.append("")

    if novelty_risks:
        lines.append("### Limites & vigilance sur la nouveauté")
        lines.extend(f"- {nr}" for nr in novelty_risks)
        lines.append("")

    if not (distinct or differences or strengths or novelty_risks):
        lines.append("Aucun élément distinctif n'a encore été caractérisé.")

    # ------------------------------------------------------------------
    lines.extend([
        "---",
        "",
        "## 5. Suggestions d'amélioration",
        "",
    ])

    if not improvements:
        lines.append("Aucune suggestion d'amélioration disponible.")
    else:
        status_label = {
            "accepted": "ACCEPTÉE",
            "rejected": "REJETÉE",
            "pending": "EN ATTENTE",
        }
        for item in improvements:
            raw_status = decisions.get(str(item.get("rank")), "pending")
            lines.extend([
                f"### #{item.get('rank')} · {item.get('title')} [{status_label.get(raw_status, 'EN ATTENTE')}]",
                f"- **Score** : {item.get('score')} | "
                f"**Pertinence** : {item.get('relevance')} | "
                f"**Faisabilité** : {item.get('feasibility')} | "
                f"**Potentiel de nouveauté** : {item.get('novelty_potential')} | "
                f"**Testabilité** : {item.get('testability')}",
                f"- **Proposition** : {item.get('description', '')}",
                f"- **Pourquoi c'est utile** : {item.get('justification', '')}",
                f"- **Plan d'évaluation proposé** : {item.get('evaluation_plan', '')}",
                "",
            ])

    recs = _clean_list(review.get("recommendations"))
    if recs:
        lines.append("### Recommandations méthodologiques complémentaires")
        lines.extend(f"- {r}" for r in recs)
        lines.append("")

    # ------------------------------------------------------------------
    lines.extend([
        "---",
        "",
        "## 6. Résumé final",
        "",
        "### Bilan global",
        f"- **Articles retenus** : {len(selected_papers)}",
        f"- **Lacunes identifiées** : {len(gaps)}",
        f"- **Faisabilité globale** : **{review.get('feasibility_level', 'n/a').upper()}** — {review.get('feasibility', '')}",
        f"- **Améliorations proposées** : {len(improvements)} "
        f"({len(accepted)} acceptée(s), {len(rejected)} rejetée(s))",
        "",
    ])

    if impr.get("improved_idea"):
        lines.extend([
            "### Idée de recherche révisée",
            f"> {impr['improved_idea']}",
            "",
        ])

    if impr.get("improved_research_questions"):
        lines.append("### Questions de recherche retenues")
        lines.extend(f"- {q}" for q in _clean_list(impr["improved_research_questions"]))
        lines.append("")

    notes = _clean_list(impr.get("notes")) + _clean_list((run.get("research_gaps") or {}).get("notes"))
    if notes:
        lines.append("### Notes de prudence")
        lines.extend(f"- {n}" for n in dict.fromkeys(notes))

    return "\n".join(lines).strip() + "\n"


def build_pdf_bytes(markdown_text: str) -> bytes | None:
    """Genere un PDF lisible sans chevauchement via PyMuPDF (fitz) si installe."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None

    doc = fitz.open()
    page = doc.new_page()
    margin = 48
    y = margin
    max_y = page.rect.height - margin

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            y += 6
            continue
        if line == "---":
            y += 4
            page.draw_line((margin, y), (page.rect.width - margin, y), color=(0.82, 0.85, 0.9))
            y += 10
            continue

        if line.startswith("# "):
            fontsize, color, wrap_w = 15, (0.06, 0.09, 0.16), 62
        elif line.startswith("## "):
            fontsize, color, wrap_w = 12.5, (0.12, 0.24, 0.54), 72
        elif line.startswith("### "):
            fontsize, color, wrap_w = 10.5, (0.06, 0.09, 0.16), 82
        else:
            fontsize, color, wrap_w = 9.5, (0.15, 0.18, 0.25), 90

        clean = (
            line.lstrip("#> ")
            .replace("**", "")
            .replace("`", "")
        )
        for chunk in textwrap.wrap(clean, width=wrap_w) or [""]:
            if y > max_y - 20:
                page = doc.new_page()
                y = margin
            page.insert_text((margin, y), chunk, fontsize=fontsize, fontname="helv", color=color)
            y += fontsize * 1.45
        y += 2

    return doc.tobytes()