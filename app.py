import pandas as pd
import streamlit as st

from ui.export import build_markdown_report, build_pdf_bytes
from ui.runner import AGENTS, run_pipeline
from ui.storage import build_demo_run, delete_run, load_history, save_run
from ui.styles import badge_html, inject_styles, kpi_card

st.set_page_config(
    page_title="SLR-Agent · Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

if "current_run" not in st.session_state:
    history = load_history()
    st.session_state["current_run"] = history[0] if history else build_demo_run(run_live_agent7=False)
if "agent_statuses" not in st.session_state:
    st.session_state["agent_statuses"] = {k: "done" for k, _ in AGENTS}

PAGES = [
    "🏠 Dashboard",
    "💡 Research Idea",
    "📚 Literature Analysis",
    "🚀 Research Improvement",
]

with st.sidebar:
    st.markdown("## 🔬 SLR-Agent")
    st.caption("Multi-Agent Research Assistant · LangChain + LangGraph")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    run = st.session_state["current_run"]
    st.markdown("**Analyse active**")
    st.caption(f"ID `{run.get('run_id', 'demo')}` · {run.get('created_at', '')}")
    st.caption(f"Domaine : {run.get('domain', 'Computer Science')}")
    if st.button("Charger la démo", width="stretch"):
        st.session_state["current_run"] = build_demo_run(run_live_agent7=False)
        st.session_state["agent_statuses"] = {k: "done" for k, _ in AGENTS}
        st.rerun()


def render_stepper(statuses: dict):
    cells = []
    for idx, (key, label) in enumerate(AGENTS, 1):
        state = statuses.get(key, "pending")
        cls = {"done": "step-done", "running": "step-run", "error": "step-err"}.get(state, "")
        icon = {"done": "✓", "running": "⏳", "error": "✕"}.get(state, "•")
        short = label.split("·")[-1].strip()
        cells.append(f'<div class="step-pill {cls}"><b>A{idx}</b> {icon}<br/>{short}</div>')
    st.markdown(f'<div class="stepper-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_evidence_list(evidences: list[dict]):
    for ev in evidences:
        meta = (
            f"[{ev.get('evidence_id', '?')}] · {ev.get('paper_id', '?')} · "
            f"Section : {ev.get('section') or 'n/a'}"
        )
        if ev.get("page") is not None:
            meta += f" · p.{ev['page']}"
        if ev.get("retrieval_score") is not None:
            meta += f" · score {ev['retrieval_score']}"
        st.markdown(
            f'<div class="evidence-box"><div class="evidence-meta">{meta}</div>{ev.get("text", "")}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 1 : DASHBOARD
# ---------------------------------------------------------------------------
if page == "🏠 Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>SLR-Agent — Revue Systématique & Amélioration Scientifique</h1>
            <p>7 agents spécialisés, RAG scientifique traçable et validation humaine pour transformer une idée brute en proposition de recherche rigoureuse.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    run = st.session_state["current_run"]
    selected = (run.get("search_results") or {}).get("selected_papers") or []
    gaps = (run.get("research_gaps") or {}).get("research_gaps") or []
    imprs = (run.get("improvements") or {}).get("improvements") or []
    decisions = run.get("decisions") or {}
    accepted = sum(1 for v in decisions.values() if v == "accepted")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Articles retenus", len(selected), "Corpus sélectionné")
    with c2:
        kpi_card("Lacunes détectées", len(gaps), "Avec preuves traçables")
    with c3:
        kpi_card("Améliorations", len(imprs), f"{accepted} acceptée(s)")
    with c4:
        feas = (run.get("critical_review") or {}).get("feasibility_level", "n/a").upper()
        kpi_card("Faisabilité", feas, "Évaluation Agent 6")

    st.subheader("Architecture du pipeline")
    render_stepper(st.session_state["agent_statuses"])

    st.subheader("Historique des analyses")
    history = load_history()
    if not history:
        st.info("Aucune analyse enregistrée pour le moment. Lancez une analyse depuis **Research Idea**.")
    else:
        for item in history:
            with st.container(border=True):
                col1, col2, col3 = st.columns([5, 1.2, 1.2])
                with col1:
                    st.markdown(f"**{item.get('research_idea', '')[:140]}**")
                    st.caption(f"ID `{item['run_id']}` · {item.get('created_at')} · {item.get('domain')}")
                with col2:
                    if st.button("Ouvrir", key=f"open_{item['run_id']}", width="stretch"):
                        st.session_state["current_run"] = item
                        st.toast(f"Analyse {item['run_id']} chargée.")
                        st.rerun()
                with col3:
                    if st.button("Supprimer", key=f"del_{item['run_id']}", width="stretch"):
                        delete_run(item["run_id"])
                        st.rerun()


# ---------------------------------------------------------------------------
# PAGE 2 : RESEARCH IDEA
# ---------------------------------------------------------------------------
elif page == "💡 Research Idea":
    st.title("💡 Soumettre une idée de recherche")
    st.caption("Décrivez votre idée et lancez le pipeline multi-agent.")

    with st.form("idea_form"):
        idea_text = st.text_area(
            "Idée de recherche *",
            value=st.session_state["current_run"].get("research_idea", ""),
            height=130,
            placeholder="Ex: Utiliser un agent RAG avec LangGraph pour détecter des lacunes...",
        )
        col1, col2 = st.columns(2)
        with col1:
            domain = st.text_input("Domaine scientifique", value="Computer Science")
            objectives = st.text_input("Objectifs clés (optionnel)")
        with col2:
            methods = st.text_input("Méthodes envisagées (optionnel)")
            year_min = st.number_input("Année minimale du corpus", min_value=2000, max_value=2026, value=2020)

        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            run_live_search = st.toggle(
                "Interroger OpenAlex + Screening LLM (plus long)",
                value=False,
            )
        with col_opt2:
            max_per_query = st.slider("Articles max par requête", 3, 25, 8, disabled=not run_live_search)

        submitted = st.form_submit_button("🚀 Lancer l'analyse multi-agent", type="primary", width="stretch")

    stepper_box = st.empty()
    with stepper_box.container():
        render_stepper(st.session_state["agent_statuses"])

    if submitted:
        if not idea_text.strip():
            st.error("Veuillez saisir une idée de recherche.")
        else:
            statuses = {k: "pending" for k, _ in AGENTS}
            with st.status("Exécution des 7 agents en cours...", expanded=True) as status_box:
                def on_step(key, state, detail):
                    statuses[key] = state
                    st.session_state["agent_statuses"] = statuses.copy()
                    with stepper_box.container():
                        render_stepper(statuses)
                    label = dict(AGENTS).get(key, key)
                    if state == "running":
                        st.write(f"⏳ **{label}** — {detail}")
                    elif state == "done":
                        st.write(f"✅ **{label}** — {detail}")

                try:
                    new_run = run_pipeline(
                        research_idea=idea_text,
                        domain=domain,
                        objectives_hint=objectives,
                        methods_hint=methods,
                        year_min=int(year_min),
                        max_per_query=int(max_per_query),
                        run_live_search=run_live_search,
                        on_step=on_step,
                    )
                    saved = save_run(new_run)
                    st.session_state["current_run"] = saved
                    status_box.update(label="Analyse terminée avec succès !", state="complete", expanded=False)
                    st.success("Analyse sauvegardée. Consultez **Literature Analysis** et **Research Improvement**.")
                except Exception as exc:
                    status_box.update(label="Erreur lors de l'exécution", state="error")
                    st.error(f"Échec du pipeline : {exc}")

    profile = st.session_state["current_run"].get("idea_profile") or {}
    if profile:
        st.subheader("Fiche structurée de l'idée (Agent 1)")
        with st.container(border=True):
            st.markdown(f"**Problème :** {profile.get('problem', '')}")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Objectifs**")
                for o in profile.get("objectives") or []:
                    st.markdown(f"- {o}")
                st.markdown("**Méthodes**")
                for m in profile.get("methods") or []:
                    st.markdown(f"- {m}")
            with c2:
                st.markdown("**Questions de recherche**")
                for q in profile.get("research_questions") or []:
                    st.markdown(f"- {q}")
                st.markdown("**Mots-clés**")
                kw_html = "".join(badge_html(k, "info") for k in (profile.get("keywords") or []))
                st.markdown(kw_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 3 : LITERATURE ANALYSIS
# ---------------------------------------------------------------------------
elif page == "📚 Literature Analysis":
    st.title("📚 Analyse de la littérature & Lacunes")
    run = st.session_state["current_run"]
    search = run.get("search_results") or {}
    comp = run.get("comparison_results") or {}
    gaps = (run.get("research_gaps") or {}).get("research_gaps") or []
    paper_profiles = run.get("paper_profiles") or []

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔎 Stratégie & Publications",
        "📄 Fiches articles (Agent 3)",
        "⚖️ Comparaison (Agent 4)",
        "🧩 Lacunes & Preuves (Agent 5)",
    ])

    with tab1:
        st.markdown("**Requêtes bibliographiques (Agent 2)**")
        for q in search.get("search_queries") or []:
            st.markdown(f"- `[{q.get('purpose', 'query')}]` {q.get('text', '')}")
        if search.get("search_summary"):
            st.info(search["search_summary"])

        selected = search.get("selected_papers") or []
        excluded = search.get("excluded_papers") or []
        filter_choice = st.radio("Afficher", ["Sélectionnés", "Exclus"], horizontal=True)
        rows = selected if filter_choice == "Sélectionnés" else excluded
        if rows:
            df = pd.DataFrame([
                {
                    "ID": p.get("paper_id"),
                    "Titre": p.get("title"),
                    "Année": p.get("year"),
                    "DOI": p.get("doi") or "",
                    "Décision / Motif": p.get("screening_reason") or "Inclus",
                }
                for p in rows
            ])
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.caption("Aucun article dans cette catégorie.")

    with tab2:
        if not paper_profiles:
            st.caption("Aucune fiche d'article disponible.")
        for pp in paper_profiles:
            with st.expander(f"{pp.get('paper_id')} — {pp.get('problem', '')[:90]}"):
                st.markdown(f"**Méthode :** {pp.get('method', '')}")
                if pp.get("contributions"):
                    st.markdown("**Contributions :** " + " ; ".join(pp["contributions"]))
                if pp.get("limitations"):
                    st.markdown("**Limites :** " + " ; ".join(pp["limitations"]))
                if pp.get("evidence"):
                    st.markdown("**Passages sources**")
                    render_evidence_list(pp["evidence"])

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("#### Similarités")
                for x in comp.get("similarities") or ["(aucune)"]:
                    st.markdown(f"- {x}")
            with st.container(border=True):
                st.markdown("#### Contributions existantes")
                for x in comp.get("existing_contributions") or ["(aucune)"]:
                    st.markdown(f"- {x}")
        with c2:
            with st.container(border=True):
                st.markdown("#### Différences & Éléments distinctifs")
                for x in (comp.get("differences") or []) + (comp.get("potentially_distinct_elements") or []):
                    st.markdown(f"- {x}")
            with st.container(border=True):
                st.markdown("#### Risques de redondance")
                for x in comp.get("redundancy_risks") or ["Aucun risque signalé."]:
                    st.markdown(f"- {x}")

    with tab4:
        if not gaps:
            st.warning("Aucune lacune détectée.")
        for idx, g in enumerate(gaps, 1):
            with st.container(border=True):
                st.markdown(
                    f"### Lacune {idx} "
                    + badge_html(g.get("type", "gap"), "info")
                    + badge_html(f"confiance : {g.get('confidence', 'low')}", g.get("confidence", "low")),
                    unsafe_allow_html=True,
                )
                st.write(g.get("description", ""))
                if g.get("supporting_papers"):
                    st.caption("Articles : " + ", ".join(g["supporting_papers"]))
                if g.get("evidence"):
                    with st.expander(f"Voir les {len(g['evidence'])} preuve(s) source(s)"):
                        render_evidence_list(g["evidence"])


# ---------------------------------------------------------------------------
# PAGE 4 : RESEARCH IMPROVEMENT
# ---------------------------------------------------------------------------
elif page == "🚀 Research Improvement":
    st.title("🚀 Critique, Améliorations & Export")
    run = st.session_state["current_run"]
    review = run.get("critical_review") or {}
    impr = run.get("improvements") or {}
    decisions = run.setdefault("decisions", {})

    tab_rev, tab_imp, tab_exp = st.tabs([
        "🧐 Revue critique (Agent 6)",
        "✨ Pistes d'amélioration (Agent 7)",
        "📥 Idée révisée & Export",
    ])

    with tab_rev:
        lvl = review.get("feasibility_level", "medium")
        st.markdown(
            f"**Faisabilité globale :** {badge_html(lvl.upper(), lvl)}",
            unsafe_allow_html=True,
        )
        st.write(review.get("feasibility", ""))

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("#### Forces")
                for s in review.get("strengths") or []:
                    st.markdown(f"- {s}")
            with st.container(border=True):
                st.markdown("#### Faiblesses & Problèmes méthodologiques")
                for w in (review.get("weaknesses") or []) + (review.get("methodological_issues") or []):
                    st.markdown(f"- {w}")
        with c2:
            with st.container(border=True):
                st.markdown("#### Risques de nouveauté & Preuves manquantes")
                for r in (review.get("novelty_risks") or []) + (review.get("missing_evidence") or []):
                    st.markdown(f"- {r}")
            with st.container(border=True):
                st.markdown("#### Recommandations")
                for rec in review.get("recommendations") or []:
                    st.markdown(f"- {rec}")

    with tab_imp:
        items = impr.get("improvements") or []
        if not items:
            st.info("Aucune piste d'amélioration générée.")
        for item in items:
            key = str(item.get("rank"))
            status = decisions.get(key, "pending")
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1.6])
                with top_l:
                    st.markdown(
                        f"### #{item.get('rank')} · {item.get('title')} "
                        + badge_html(f"Score {item.get('score')}", "info")
                        + badge_html(status.upper(), status),
                        unsafe_allow_html=True,
                    )
                with top_r:
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("✅ Accepter", key=f"acc_{key}", width="stretch"):
                            decisions[key] = "accepted"
                            save_run(run)
                            st.rerun()
                    with b2:
                        if st.button("❌ Rejeter", key=f"rej_{key}", width="stretch"):
                            decisions[key] = "rejected"
                            save_run(run)
                            st.rerun()

                st.write(item.get("description", ""))
                st.markdown(
                    badge_html(f"Pertinence : {item.get('relevance')}", item.get("relevance"))
                    + badge_html(f"Faisabilité : {item.get('feasibility')}", item.get("feasibility"))
                    + badge_html(f"Nouveauté : {item.get('novelty_potential')}", item.get("novelty_potential"))
                    + badge_html(f"Testabilité : {item.get('testability')}", item.get("testability")),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Justification :** {item.get('justification', '')}")
                st.markdown(f"**Plan d'évaluation :** {item.get('evaluation_plan', '')}")
                if item.get("evidence"):
                    with st.expander("Références & passages sources"):
                        render_evidence_list(item["evidence"])

    with tab_exp:
        md_report = build_markdown_report(run)

        st.subheader("📄 Rapport final structuré")
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇️ Télécharger le rapport (.md)",
                data=md_report,
                file_name=f"slr_report_{run.get('run_id', 'export')}.md",
                mime="text/markdown",
                width="stretch",
                type="primary",
            )
        with col_dl2:
            pdf_bytes = build_pdf_bytes(md_report)
            if pdf_bytes:
                st.download_button(
                    "⬇️ Télécharger le rapport (.pdf)",
                    data=pdf_bytes,
                    file_name=f"slr_report_{run.get('run_id', 'export')}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            else:
                st.caption("Export PDF disponible automatiquement si `pymupdf` est installé.")

        st.divider()

        idea_profile = run.get("idea_profile") or {}
        search = run.get("search_results") or {}
        comp = run.get("comparison_results") or {}
        gaps = (run.get("research_gaps") or {}).get("research_gaps") or []
        items = impr.get("improvements") or []

        with st.container(border=True):
            st.markdown("### 1. Idée initiale")
            st.info(run.get("research_idea") or idea_profile.get("problem") or "Non renseignée.")
            if idea_profile.get("objectives"):
                st.markdown("**Objectifs :** " + " · ".join(idea_profile["objectives"]))
            if idea_profile.get("methods"):
                st.markdown("**Méthodes :** " + " · ".join(idea_profile["methods"]))

        with st.container(border=True):
            st.markdown("### 2. Recherches similaires existantes")
            selected_p = search.get("selected_papers") or []
            st.caption(f"{len(selected_p)} article(s) retenu(s) dans le corpus.")
            for p in selected_p[:10]:
                st.markdown(f"- **[{p.get('paper_id')}]** {p.get('title')} ({p.get('year') or 'n/a'})")
            if comp.get("similarities"):
                st.markdown("**Similarités clés :**")
                for s in comp["similarities"]:
                    st.markdown(f"- {s}")

        with st.container(border=True):
            st.markdown("### 3. Lacunes identifiées")
            if not gaps:
                st.caption("Aucune lacune détectée.")
            for i, g in enumerate(gaps, 1):
                st.markdown(
                    f"**Lacune {i}** "
                    + badge_html(g.get("type", "gap"), "info")
                    + badge_html(f"confiance : {g.get('confidence', 'low')}", g.get("confidence", "low"))
                    + f" — {g.get('description', '')}",
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown("### 4. Nouveauté dans l'idée")
            novelty_items = (comp.get("potentially_distinct_elements") or []) + (comp.get("differences") or [])
            if novelty_items:
                for n in dict.fromkeys(novelty_items):
                    st.markdown(f"- {n}")
            if review.get("novelty_risks"):
                st.markdown("**Points de vigilance sur la nouveauté :**")
                for nr in review["novelty_risks"]:
                    st.markdown(f"- {nr}")

        with st.container(border=True):
            st.markdown("### 5. Suggestions d'amélioration")
            for item in items:
                status = decisions.get(str(item.get("rank")), "pending")
                st.markdown(
                    f"**#{item.get('rank')} · {item.get('title')}** "
                    + badge_html(status.upper(), status)
                    + badge_html(f"Score {item.get('score')}", "info"),
                    unsafe_allow_html=True,
                )
                st.caption(item.get("description", ""))

        with st.container(border=True):
            st.markdown("### 6. Résumé final")
            c1, c2, c3 = st.columns(3)
            c1.metric("Articles retenus", len(search.get("selected_papers") or []))
            c2.metric("Lacunes", len(gaps))
            c3.metric("Faisabilité", (review.get("feasibility_level") or "n/a").upper())
            st.markdown("**Idée révisée :**")
            st.success(impr.get("improved_idea") or "Non générée.")
            if impr.get("improved_research_questions"):
                st.markdown("**Nouvelles questions de recherche :**")
                for q in impr["improved_research_questions"]:
                    st.markdown(f"- {q}")

        with st.expander("Voir le rapport complet en Markdown brut"):
            st.markdown(md_report)