"""
╔══════════════════════════════════════════════════════════════╗
║      ML Resume Screening System — Streamlit Web App         ║
║      app.py                                                  ║
╠══════════════════════════════════════════════════════════════╣
║  Run:  streamlit run app.py                                  ║
╚══════════════════════════════════════════════════════════════╝
"""

import io
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import streamlit as st

# ── Import our screening module ───────────────────────────────────
from resume_screener import (
    ResumeScreener,
    generate_synthetic_training_data,
    SKILL_TAXONOMY,
    MODEL_DIR,
    OUTPUT_DIR,
)

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Base ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1117 50%, #0a1628 100%);
}

/* ── Header Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1f35 0%, #0f1923 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(88,166,255,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    color: #e6edf3;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    color: #58a6ff;
    font-size: 0.95rem;
    font-weight: 500;
    margin: 0;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Metric Cards ── */
.metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: border-color 0.2s, transform 0.2s;
}
.metric-card:hover {
    border-color: #58a6ff;
    transform: translateY(-2px);
}
.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.1;
}
.metric-label {
    font-size: 0.8rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}

/* ── Decision Badge ── */
.decision-selected {
    background: linear-gradient(135deg, #0d2818, #1a4a2e);
    border: 2px solid #3fb950;
    border-radius: 12px;
    padding: 1.4rem;
    text-align: center;
}
.decision-rejected {
    background: linear-gradient(135deg, #2d1117, #4a1a1a);
    border: 2px solid #f85149;
    border-radius: 12px;
    padding: 1.4rem;
    text-align: center;
}
.decision-text {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.3px;
}

/* ── Skill Tags ── */
.skill-tag-match {
    display: inline-block;
    background: rgba(63, 185, 80, 0.15);
    border: 1px solid rgba(63, 185, 80, 0.4);
    color: #3fb950;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    margin: 3px;
    font-weight: 500;
}
.skill-tag-missing {
    display: inline-block;
    background: rgba(248, 81, 73, 0.15);
    border: 1px solid rgba(248, 81, 73, 0.4);
    color: #f85149;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    margin: 3px;
    font-weight: 500;
}
.skill-tag-extra {
    display: inline-block;
    background: rgba(88, 166, 255, 0.12);
    border: 1px solid rgba(88, 166, 255, 0.35);
    color: #58a6ff;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    margin: 3px;
    font-weight: 500;
}

/* ── Section Headers ── */
.section-header {
    font-size: 1.15rem;
    font-weight: 600;
    color: #e6edf3;
    border-left: 3px solid #58a6ff;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

/* ── Info Box ── */
.info-box {
    background: rgba(88,166,255,0.07);
    border: 1px solid rgba(88,166,255,0.2);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #8b949e;
    font-size: 0.87rem;
    line-height: 1.6;
}

/* ── Upload Zone ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #30363d !important;
    border-radius: 12px !important;
    background: rgba(22, 27, 34, 0.6) !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #58a6ff !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s, transform 0.1s !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    color: #8b949e !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom-color: #58a6ff !important;
}

/* ── DataFrame ── */
[data-testid="stDataFrame"] {
    border: 1px solid #21262d;
    border-radius: 8px;
}

/* ── Divider ── */
hr {
    border-color: #21262d !important;
}

/* ── Progress bar ── */
.score-bar-wrap {
    background: #21262d;
    border-radius: 8px;
    height: 10px;
    overflow: hidden;
    margin: 6px 0 2px;
}
.score-bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.8s ease;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

COLOURS = {
    "primary" : "#58a6ff",
    "success" : "#3fb950",
    "danger"  : "#f85149",
    "warning" : "#d29922",
    "accent"  : "#bc8cff",
    "muted"   : "#8b949e",
}

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor"  : "#161b22",
    "axes.edgecolor"  : "#30363d",
    "text.color"      : "#c9d1d9",
    "axes.labelcolor" : "#c9d1d9",
    "xtick.color"     : "#c9d1d9",
    "ytick.color"     : "#c9d1d9",
    "grid.color"      : "#21262d",
    "axes.grid"       : True,
    "font.size"       : 10,
})


def score_colour(score: float) -> str:
    if score >= 75: return COLOURS["success"]
    if score >= 55: return COLOURS["warning"]
    return COLOURS["danger"]


def score_label(score: float) -> str:
    if score >= 75: return "Strong Match"
    if score >= 55: return "Moderate Match"
    return "Weak Match"


def skill_tags_html(skills: list, tag_class: str) -> str:
    if not skills:
        return "<span style='color:#8b949e;font-size:0.85rem'>None found</span>"
    return "".join(f'<span class="{tag_class}">{s}</span>' for s in skills)


@st.cache_resource(show_spinner="🌲 Training Random Forest model...")
def load_screener() -> ResumeScreener:
    """Cache the screener so model isn't retrained on every interaction."""
    screener = ResumeScreener()
    screener.train(
        df=generate_synthetic_training_data(600),
        save_path=str(MODEL_DIR / "rf_screener.joblib"),
    )
    return screener


def save_upload(uploaded_file) -> str:
    """Save a Streamlit UploadedFile to a temp file and return its path."""
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


# ══════════════════════════════════════════════════════════════════
# CHART FUNCTIONS (Matplotlib → Streamlit)
# ══════════════════════════════════════════════════════════════════

def fig_gauge(ats_score: float, name: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3.2))
    colour = score_colour(ats_score)
    ax.barh(0, 100,      height=0.55, color="#21262d", edgecolor="#30363d")
    ax.barh(0, ats_score, height=0.55, color=colour,   edgecolor=colour)
    for thr, lbl, c in [(55, "55", COLOURS["warning"]),
                        (75, "75", COLOURS["success"])]:
        ax.axvline(thr, color=c, linestyle="--", lw=1.2, alpha=0.7)
        ax.text(thr + 0.5, 0.38, lbl, color=c, fontsize=8, va="center")
    ax.text(ats_score / 2, 0, f"{ats_score:.1f}%",
            ha="center", va="center", fontsize=18,
            fontweight="bold", color="white")
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 0.75)
    ax.set_yticks([]); ax.set_xlabel("ATS Match Score (%)")
    ax.set_title(f"ATS Score — {name}", fontsize=11, pad=8)
    fig.tight_layout()
    return fig


def fig_similarity(tfidf: float, w2v: float, ats: float) -> plt.Figure:
    labels  = ["TF-IDF", "Word2Vec", "ATS Score"]
    values  = [tfidf, w2v, ats]
    colours = [COLOURS["primary"], COLOURS["accent"], score_colour(ats)]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(labels, values, color=colours, width=0.5, edgecolor="#30363d")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1,
                f"{v:.1f}%", ha="center", fontsize=9,
                fontweight="bold", color="white")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)")
    ax.set_title("Similarity Breakdown", fontsize=11, pad=8)
    ax.axhline(75, color=COLOURS["warning"], linestyle="--", lw=1,
               label="Target 75%")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_skill_donut(matched: int, missing: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.2))
    if matched + missing == 0:
        ax.text(0.5, 0.5, "No skills\nextracted",
                ha="center", va="center", color=COLOURS["muted"],
                transform=ax.transAxes, fontsize=11)
        ax.axis("off")
    else:
        wedges, texts, autotexts = ax.pie(
            [matched, missing],
            labels=[f"Matched ({matched})", f"Missing ({missing})"],
            colors=[COLOURS["success"], COLOURS["danger"]],
            autopct="%1.0f%%", startangle=90,
            wedgeprops=dict(width=0.52, edgecolor="#0d1117", linewidth=2),
            textprops={"color": "white", "fontsize": 9},
        )
        for at in autotexts:
            at.set_color("white"); at.set_fontsize(8)
    ax.set_title("Skill Coverage", fontsize=11, pad=8)
    fig.tight_layout()
    return fig


def fig_category_bars(breakdown: dict) -> plt.Figure:
    cats   = list(breakdown.keys())
    scores = [breakdown[c]["match_pct"] for c in cats]
    colours = [score_colour(s) for s in scores]

    fig, ax = plt.subplots(figsize=(6, max(3, len(cats) * 0.55 + 1)))
    y = range(len(cats))
    ax.barh(list(y), scores, color=colours, edgecolor="#30363d", height=0.6)
    ax.set_yticks(list(y)); ax.set_yticklabels(cats, fontsize=9)
    ax.set_xlim(0, 115)
    for i, s in enumerate(scores):
        ax.text(s + 1, i, f"{s:.0f}%", va="center", fontsize=9, color="white")
    ax.set_xlabel("Match (%)")
    ax.set_title("Match by Skill Category", fontsize=11, pad=8)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    candidate_name = st.text_input(
        "Candidate Name", value="Candidate",
        placeholder="e.g. John Smith",
        help="Name shown in the results report."
    )

    st.markdown("**ATS Score Weights**")
    w_tfidf = st.slider("TF-IDF weight",   0.1, 0.7, 0.45, 0.05)
    w_w2v   = st.slider("Word2Vec weight", 0.1, 0.7, 0.30, 0.05)
    w_skill = st.slider("Skill weight",    0.1, 0.7, 0.25, 0.05)
    total_w = w_tfidf + w_w2v + w_skill
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"⚠️ Weights sum to {total_w:.2f}. They will be normalised.")
    norm = total_w
    weights = (w_tfidf / norm, w_w2v / norm, w_skill / norm)

    st.markdown("---")
    st.markdown("**Selection Threshold**")
    threshold = st.slider("Min ATS Score (%)", 40, 85, 60)

    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <b>📖 How it works</b><br><br>
    1. Upload Resume (PDF/TXT)<br>
    2. Upload Job Description (PDF/TXT)<br>
    3. Click <b>Screen Candidate</b><br>
    4. View ATS score, skill gap & decision<br><br>
    <b>Technique Stack:</b><br>
    TF-IDF · Word2Vec · Cosine Similarity · Random Forest
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<p style='color:#8b949e;font-size:0.75rem;text-align:center'>"
        "ML Resume Screener v1.0<br>"
        "Classical NLP · No LLM APIs</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════

# ── Hero Banner ───────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <p class="hero-title">🎯 ML Resume Screening System</p>
  <p class="hero-subtitle">
    TF-IDF · Word2Vec · Cosine Similarity · Random Forest · ATS Scoring
  </p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────
tab_single, tab_batch, tab_model, tab_guide = st.tabs([
    "📄 Single Screening",
    "👥 Batch Screening",
    "📊 Model Analytics",
    "📖 User Guide",
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — SINGLE CANDIDATE SCREENING
# ══════════════════════════════════════════════════════════════════
with tab_single:

    st.markdown('<p class="section-header">📂 Upload Documents</p>',
                unsafe_allow_html=True)

    col_r, col_j = st.columns(2, gap="large")

    with col_r:
        st.markdown("**📄 Resume**")
        resume_file = st.file_uploader(
            "Upload Resume",
            type=["pdf", "txt"],
            key="resume_upload",
            label_visibility="collapsed",
            help="Accepts PDF or plain-text (.txt) files. Max 10 MB.",
        )
        if resume_file:
            st.success(f"✅ {resume_file.name}  ({resume_file.size/1024:.1f} KB)")

    with col_j:
        st.markdown("**📋 Job Description**")
        jd_file = st.file_uploader(
            "Upload Job Description",
            type=["pdf", "txt"],
            key="jd_upload",
            label_visibility="collapsed",
            help="Accepts PDF or plain-text (.txt) files. Max 10 MB.",
        )
        if jd_file:
            st.success(f"✅ {jd_file.name}  ({jd_file.size/1024:.1f} KB)")

    st.markdown("")

    # ── Screen Button ────────────────────────────────────────────
    col_btn, col_demo = st.columns([1, 4])
    with col_btn:
        run_btn = st.button("🚀 Screen Candidate", use_container_width=True)
    with col_demo:
        demo_btn = st.button("🔬 Run Demo (Sample Data)", use_container_width=False)

    # ── Handle Demo ──────────────────────────────────────────────
    if demo_btn:
        # Write sample files to disk
        SAMPLE_RESUME_TEXT = """John Smith — Senior Data Scientist
        Skills: Python, TensorFlow, PyTorch, Scikit-learn, NLP, BERT, Transformers,
        SpaCy, NLTK, Gensim, Word2Vec, TF-IDF, Apache Spark, Kafka, MLflow,
        Docker, Kubernetes, AWS SageMaker, GCP, PostgreSQL, MongoDB, Random Forest,
        XGBoost, LightGBM, CI/CD, Airflow, Pandas, NumPy, Matplotlib, Tableau
        Experience: 5 years. Built production ML pipelines. Led NLP team.
        Education: M.S. Computer Science, Stanford University"""

        SAMPLE_JD_TEXT = """Senior ML Engineer — Required Skills:
        Python, TensorFlow or PyTorch, Scikit-learn, NLP, BERT, Transformers,
        SpaCy, NLTK, Gensim, Word2Vec, TF-IDF, Apache Spark, Docker,
        Kubernetes, AWS or GCP, SQL, MongoDB, Random Forest, XGBoost,
        MLflow, CI/CD, communication, teamwork, agile
        Requirements: 4+ years ML experience, M.S. preferred"""

        Path("sample_data").mkdir(exist_ok=True)
        with open("sample_data/_demo_resume.txt", "w") as f:
            f.write(SAMPLE_RESUME_TEXT)
        with open("sample_data/_demo_jd.txt", "w") as f:
            f.write(SAMPLE_JD_TEXT)

        with st.spinner("🔄 Running demo screening pipeline..."):
            screener = load_screener()
            # Patch weights
            from resume_screener import compute_ats_score as _ats_fn
            result = screener.screen(
                "sample_data/_demo_resume.txt",
                "sample_data/_demo_jd.txt",
                "Demo Candidate",
            )
            result["ats_score"] = _ats_fn(
                result["tfidf_similarity"]/100,
                result["w2v_similarity"]/100,
                result["skill_gap"]["match_ratio"],
                weights,
            )
        st.session_state["result"] = result
        st.session_state["candidate_name"] = "Demo Candidate"

    # ── Handle Real Upload ────────────────────────────────────────
    if run_btn:
        if not resume_file or not jd_file:
            st.error("⚠️ Please upload both a Resume and a Job Description.")
        else:
            with st.spinner("🔄 Running screening pipeline…"):
                resume_path = save_upload(resume_file)
                jd_path     = save_upload(jd_file)
                screener    = load_screener()
                from resume_screener import compute_ats_score as _ats_fn
                result = screener.screen(resume_path, jd_path, candidate_name)
                result["ats_score"] = _ats_fn(
                    result["tfidf_similarity"]/100,
                    result["w2v_similarity"]/100,
                    result["skill_gap"]["match_ratio"],
                    weights,
                )
            st.session_state["result"] = result
            st.session_state["candidate_name"] = candidate_name

    # ── Render Results ────────────────────────────────────────────
    if "result" in st.session_state:
        result    = st.session_state["result"]
        cname     = st.session_state.get("candidate_name", "Candidate")
        skill_gap = result["skill_gap"]
        pred      = result["prediction"]
        ats       = result["ats_score"]

        st.markdown("---")
        st.markdown(f'<p class="section-header">📊 Results — {cname}</p>',
                    unsafe_allow_html=True)

        # ── Top Metric Row ────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)

        def metric_card(col, value, label, colour):
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-value" style="color:{colour}">{value}</div>
              <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

        metric_card(m1, f"{ats:.1f}%",
                    "ATS Score", score_colour(ats))
        metric_card(m2, f"{result['tfidf_similarity']:.1f}%",
                    "TF-IDF Match", COLOURS["primary"])
        metric_card(m3, f"{result['w2v_similarity']:.1f}%",
                    "Word2Vec Match", COLOURS["accent"])
        metric_card(m4, f"{round(skill_gap['match_ratio']*100,1)}%",
                    "Skill Match", COLOURS["success"])
        metric_card(m5, f"{pred['confidence']}%",
                    "Confidence", COLOURS["warning"])

        st.markdown("")

        # ── Decision Banner ───────────────────────────────────────
        dec_class = ("decision-selected" if pred["label"] == 1
                     else "decision-rejected")
        dec_colour = COLOURS["success"] if pred["label"] == 1 else COLOURS["danger"]
        band = score_label(ats)

        st.markdown(f"""
        <div class="{dec_class}">
          <div class="decision-text" style="color:{dec_colour}">
            {pred['prediction']}
          </div>
          <p style="color:#8b949e;margin:0.4rem 0 0;font-size:0.9rem">
            {band} &nbsp;·&nbsp; Hire probability: {pred['hire_proba']}%
            &nbsp;·&nbsp; ATS: {ats:.1f}% (threshold: {threshold}%)
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # ── Charts Row ────────────────────────────────────────────
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            st.pyplot(fig_gauge(ats, cname), use_container_width=True)
        with ch2:
            st.pyplot(
                fig_similarity(result["tfidf_similarity"],
                               result["w2v_similarity"], ats),
                use_container_width=True,
            )
        with ch3:
            st.pyplot(
                fig_skill_donut(len(skill_gap["matching_skills"]),
                                len(skill_gap["missing_skills"])),
                use_container_width=True,
            )

        st.markdown("")

        # ── Skill Gap Section ─────────────────────────────────────
        st.markdown('<p class="section-header">🔍 Skill Gap Analysis</p>',
                    unsafe_allow_html=True)

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown("**✅ Matching Skills**")
            st.markdown(
                skill_tags_html(skill_gap["matching_skills"], "skill-tag-match"),
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown("**❌ Missing Skills**")
            st.markdown(
                skill_tags_html(skill_gap["missing_skills"], "skill-tag-missing"),
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown("**➕ Additional Skills (Resume)**")
            st.markdown(
                skill_tags_html(skill_gap["extra_skills"][:12], "skill-tag-extra"),
                unsafe_allow_html=True,
            )

        # ── Category Breakdown ────────────────────────────────────
        st.markdown("")
        if skill_gap.get("category_breakdown"):
            st.pyplot(
                fig_category_bars(skill_gap["category_breakdown"]),
                use_container_width=True,
            )

        # ── Category Detail Table ─────────────────────────────────
        bd = skill_gap["category_breakdown"]
        if bd:
            rows = [
                {
                    "Category"  : cat,
                    "Required"  : ", ".join(v["required"])  or "—",
                    "Matched"   : ", ".join(v["matched"])   or "—",
                    "Missing"   : ", ".join(v["missing"])   or "—",
                    "Match %"   : f"{v['match_pct']}%",
                }
                for cat, v in bd.items() if v["required"]
            ]
            if rows:
                st.markdown('<p class="section-header">📋 Category Breakdown</p>',
                            unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

        # ── Download Button ───────────────────────────────────────
        st.markdown("---")
        export_data = {
            "candidate_name"   : cname,
            "ats_score"        : ats,
            "tfidf_similarity" : result["tfidf_similarity"],
            "w2v_similarity"   : result["w2v_similarity"],
            "skill_match_pct"  : round(skill_gap["match_ratio"] * 100, 2),
            "matching_skills"  : skill_gap["matching_skills"],
            "missing_skills"   : skill_gap["missing_skills"],
            "decision"         : pred["prediction"],
            "confidence_pct"   : pred["confidence"],
            "hire_probability" : pred["hire_proba"],
        }
        st.download_button(
            label="⬇️ Download JSON Report",
            data=json.dumps(export_data, indent=2),
            file_name=f"screening_{cname.replace(' ','_')}.json",
            mime="application/json",
        )


# ══════════════════════════════════════════════════════════════════
# TAB 2 — BATCH SCREENING
# ══════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown('<p class="section-header">👥 Batch Candidate Screening</p>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Upload multiple resumes and one Job Description to rank all candidates by ATS score.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")

    batch_resumes = st.file_uploader(
        "📎 Upload Resumes (select multiple)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="batch_resumes",
    )
    batch_jd = st.file_uploader(
        "📋 Upload Job Description",
        type=["pdf", "txt"],
        key="batch_jd",
    )

    if batch_resumes:
        st.info(f"📁 {len(batch_resumes)} resume(s) ready")

    run_batch = st.button("🚀 Run Batch Screening", key="batch_run")

    if run_batch:
        if not batch_resumes or not batch_jd:
            st.error("Please upload at least one resume and a job description.")
        else:
            screener   = load_screener()
            jd_path    = save_upload(batch_jd)
            paths      = [save_upload(f) for f in batch_resumes]
            names      = [Path(f.name).stem for f in batch_resumes]

            progress = st.progress(0, text="Screening candidates...")
            records  = []

            for i, (path, name) in enumerate(zip(paths, names)):
                try:
                    r = screener.screen(path, jd_path, name)
                    from resume_screener import compute_ats_score as _ats_fn
                    ats = _ats_fn(
                        r["tfidf_similarity"]/100,
                        r["w2v_similarity"]/100,
                        r["skill_gap"]["match_ratio"],
                        weights,
                    )
                    records.append({
                        "Rank"             : "—",
                        "Candidate"        : name,
                        "ATS Score (%)"    : ats,
                        "TF-IDF (%)"       : r["tfidf_similarity"],
                        "W2V (%)"          : r["w2v_similarity"],
                        "Skill Match (%)"  : round(r["skill_gap"]["match_ratio"]*100,1),
                        "Matched Skills"   : len(r["skill_gap"]["matching_skills"]),
                        "Missing Skills"   : len(r["skill_gap"]["missing_skills"]),
                        "Decision"         : r["prediction"]["prediction"],
                        "Confidence (%)"   : r["prediction"]["confidence"],
                    })
                except Exception as e:
                    st.warning(f"⚠️ Could not screen {name}: {e}")
                progress.progress((i+1)/len(paths),
                                  text=f"Screened {i+1}/{len(paths)}: {name}")

            progress.empty()

            if records:
                df_batch = (
                    pd.DataFrame(records)
                    .sort_values("ATS Score (%)", ascending=False)
                    .reset_index(drop=True)
                )
                df_batch["Rank"] = df_batch.index + 1

                st.markdown(
                    f'<p class="section-header">🏆 Rankings ({len(df_batch)} Candidates)</p>',
                    unsafe_allow_html=True,
                )
                st.dataframe(df_batch, use_container_width=True, hide_index=True)

                # Bar chart
                fig_b, ax_b = plt.subplots(
                    figsize=(10, max(4, len(df_batch) * 0.55 + 1.5))
                )
                colours_b = [score_colour(s) for s in df_batch["ATS Score (%)"]]
                ax_b.barh(
                    df_batch["Candidate"], df_batch["ATS Score (%)"],
                    color=colours_b, edgecolor="#30363d",
                )
                for i, (name, score) in enumerate(
                    zip(df_batch["Candidate"], df_batch["ATS Score (%)"])
                ):
                    ax_b.text(score + 0.5, i, f"{score:.1f}%",
                              va="center", fontsize=9, color="white")
                ax_b.axvline(threshold, color=COLOURS["warning"],
                             linestyle="--", lw=1.2,
                             label=f"Threshold ({threshold}%)")
                ax_b.set_xlim(0, 115)
                ax_b.set_xlabel("ATS Score (%)")
                ax_b.set_title("Candidate Rankings", fontsize=12)
                ax_b.legend(fontsize=9)
                ax_b.invert_yaxis()
                fig_b.tight_layout()
                st.pyplot(fig_b, use_container_width=True)

                csv = df_batch.to_csv(index=False)
                st.download_button(
                    "⬇️ Download Rankings CSV",
                    data=csv,
                    file_name="batch_screening_results.csv",
                    mime="text/csv",
                )


# ══════════════════════════════════════════════════════════════════
# TAB 3 — MODEL ANALYTICS
# ══════════════════════════════════════════════════════════════════
with tab_model:
    st.markdown('<p class="section-header">📊 Random Forest Model Analytics</p>',
                unsafe_allow_html=True)

    screener = load_screener()
    if screener.metrics:
        metrics = screener.metrics

        # KPIs
        k1, k2, k3, k4 = st.columns(4)

        def kpi(col, val, label, colour):
            col.markdown(f"""
            <div class="metric-card">
              <div class="metric-value" style="color:{colour}">{val}</div>
              <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

        kpi(k1, f"{metrics['accuracy']*100:.2f}%",
            "Test Accuracy",  COLOURS["success"])
        kpi(k2, f"{metrics['roc_auc']:.4f}",
            "ROC-AUC Score",  COLOURS["primary"])
        kpi(k3, f"{metrics['cv_mean']*100:.2f}%",
            "5-Fold CV Mean", COLOURS["accent"])
        kpi(k4, f"±{metrics['cv_std']*100:.2f}%",
            "CV Std Dev",     COLOURS["warning"])

        st.markdown("")

        # Charts
        c1, c2 = st.columns(2)

        with c1:
            # ROC Curve
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(metrics["y_test"], metrics["y_proba"])
            fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
            ax_roc.plot(fpr, tpr, color=COLOURS["primary"], lw=2.5,
                        label=f"AUC = {metrics['roc_auc']:.4f}")
            ax_roc.plot([0,1],[0,1],"--", color=COLOURS["muted"], lw=1)
            ax_roc.fill_between(fpr, tpr, alpha=0.1, color=COLOURS["primary"])
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curve", fontsize=11)
            ax_roc.legend(fontsize=9)
            fig_roc.tight_layout()
            st.pyplot(fig_roc, use_container_width=True)

        with c2:
            # Confusion Matrix
            import seaborn as sns
            cm = metrics["conf_matrix"]
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected","Selected"],
                yticklabels=["Rejected","Selected"],
                ax=ax_cm, linewidths=0.5,
                linecolor="#30363d",
            )
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            ax_cm.set_title("Confusion Matrix", fontsize=11)
            fig_cm.tight_layout()
            st.pyplot(fig_cm, use_container_width=True)

        # Feature Importances
        st.markdown(
            '<p class="section-header">🌲 Feature Importances</p>',
            unsafe_allow_html=True,
        )
        imp_items = sorted(
            metrics["feature_importances"].items(), key=lambda x: x[1]
        )
        feats, vals = zip(*imp_items)
        fig_fi, ax_fi = plt.subplots(figsize=(8, 4))
        bar_c = plt.cm.Blues(np.linspace(0.4, 1.0, len(feats)))
        ax_fi.barh(feats, vals, color=bar_c, edgecolor="#30363d")
        for i, (_, v) in enumerate(imp_items):
            ax_fi.text(v + 0.002, i, f"{v:.3f}", va="center",
                       fontsize=9, color="white")
        ax_fi.set_xlabel("Importance (Gini)")
        ax_fi.set_title("Random Forest Feature Importances", fontsize=11)
        fig_fi.tight_layout()
        st.pyplot(fig_fi, use_container_width=True)

        # Classification Report
        st.markdown(
            '<p class="section-header">📋 Classification Report</p>',
            unsafe_allow_html=True,
        )
        report_df = pd.DataFrame(metrics["report"]).T
        st.dataframe(
            report_df.style.format(precision=3),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════
# TAB 4 — USER GUIDE
# ══════════════════════════════════════════════════════════════════
with tab_guide:
    st.markdown("""
    ## 📖 How to Use This App

    ---

    ### 🚀 Quick Start (3 Steps)

    **Step 1 — Upload Resume**
    - Go to **Single Screening** tab
    - Click the Resume upload box
    - Select a `.pdf` or `.txt` file from your computer
    - Supported formats: PDF (multi-page OK), plain text `.txt`

    **Step 2 — Upload Job Description**
    - Click the Job Description upload box
    - Upload the JD as `.pdf` or `.txt`
    - You can copy-paste JD text into a `.txt` file if needed

    **Step 3 — Click Screen Candidate**
    - Set candidate name in the sidebar
    - Click **🚀 Screen Candidate**
    - Results appear in ~5–15 seconds

    ---

    ### 📊 Understanding Your Results

    | Metric | Meaning |
    |---|---|
    | **ATS Score** | Weighted composite score (TF-IDF + W2V + Skills) |
    | **TF-IDF Match** | Keyword/phrase overlap between resume & JD |
    | **Word2Vec Match** | Semantic (meaning-level) similarity |
    | **Skill Match** | % of JD skills found in resume |
    | **Matching Skills** | Skills present in both resume and JD |
    | **Missing Skills** | JD-required skills absent from resume |

    **Score Bands:**
    - 🟢 **75–100%** → Strong Match — Highly recommended
    - 🟡 **55–74%** → Moderate Match — Worth interviewing
    - 🔴 **0–54%** → Weak Match — Likely to be screened out

    ---

    ### 👥 Batch Screening
    - Upload **multiple resumes** at once (Ctrl+click)
    - Upload **one Job Description**
    - App ranks all candidates by ATS score
    - Download results as CSV

    ---

    ### ⚙️ Customisation (Sidebar)
    - **Weights**: Adjust how much TF-IDF, Word2Vec, and Skill matching contribute to ATS
    - **Threshold**: Minimum ATS score for "Selected" recommendation
    - **Candidate Name**: Appears in downloaded reports

    ---

    ### 📁 Supported File Types
    | Type | Extension | Notes |
    |---|---|---|
    | PDF Resume | `.pdf` | Multi-page, text-based PDFs |
    | Text Resume | `.txt` | Plain text, UTF-8 encoding |
    | PDF Job Description | `.pdf` | Text-based PDFs |
    | Text Job Description | `.txt` | Plain text, UTF-8 encoding |

    > **Tip:** Scanned PDFs (image-only) may not extract text correctly. Use text-based PDFs for best results.

    ---

    ### 🔬 Technical Stack
    | Component | Technology |
    |---|---|
    | PDF Extraction | pdfplumber |
    | Text Preprocessing | SpaCy + NLTK (lemmatisation, stopwords) |
    | TF-IDF Vectors | Scikit-learn TfidfVectorizer |
    | Word Embeddings | Gensim Word2Vec (Skip-Gram, 100-dim) |
    | Similarity | Cosine Similarity |
    | Classifier | Random Forest (200 trees, cross-validated) |
    | Skill Extraction | Regex-based taxonomy matching (9 categories) |

    ---
    """)
