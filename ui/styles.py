import html
import streamlit as st

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
    color: #FFFFFF;
    padding: 1.6rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -12px rgba(37, 99, 235, 0.45);
}
.hero-banner h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.hero-banner p {
    margin: 0;
    color: #DBEAFE;
    font-size: 0.98rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    font-weight: 600;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.2rem;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #475569;
    margin-top: 0.15rem;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-bottom: 0.25rem;
}
.badge-high { background: #DCFCE7; color: #166534; }
.badge-medium { background: #FEF3C7; color: #92400E; }
.badge-low { background: #FEE2E2; color: #991B1B; }
.badge-info { background: #DBEAFE; color: #1E40AF; }
.badge-neutral { background: #F1F5F9; color: #334155; }
.evidence-box {
    background: #F8FAFC;
    border-left: 3px solid #2563EB;
    padding: 0.75rem 1rem;
    border-radius: 0 10px 10px 0;
    margin: 0.45rem 0;
    font-size: 0.9rem;
    color: #1E293B;
}
.evidence-meta {
    font-size: 0.78rem;
    color: #475569;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.stepper-grid {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 0.5rem;
    margin: 0.8rem 0 1.2rem 0;
}
.step-pill {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.6rem 0.5rem;
    text-align: center;
    font-size: 0.78rem;
}
.step-done { border-color: #22C55E; background: #F0FDF4; color: #166534; }
.step-run  { border-color: #2563EB; background: #EFF6FF; color: #1E40AF; font-weight: 600; }
.step-err  { border-color: #EF4444; background: #FEF2F2; color: #991B1B; }
</style>
"""


def inject_styles():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def badge_html(label: str, level: str = "info") -> str:
    cls = {
        "high": "badge-high",
        "accepted": "badge-high",
        "medium": "badge-medium",
        "pending": "badge-medium",
        "low": "badge-low",
        "rejected": "badge-low",
        "info": "badge-info",
    }.get(str(level).lower(), "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(str(label))}</span>'


def kpi_card(label: str, value, sub: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )