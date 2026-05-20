import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Semantic Drift Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* App header */
.app-header {
    background: linear-gradient(135deg, #0D1B2A 0%, #1B2A4A 60%, #0D9488 100%);
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: rgba(13,148,136,0.15);
    border-radius: 50%;
}
.app-header h1 {
    font-family: 'Space Mono', monospace;
    color: #ffffff;
    font-size: 1.8rem;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.app-header p {
    color: #94A3B8;
    margin: 0;
    font-size: 0.95rem;
}
.app-header .tag {
    display: inline-block;
    background: rgba(13,148,136,0.25);
    border: 1px solid #0D9488;
    color: #14B8A6;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 2px 10px;
    border-radius: 20px;
    margin-bottom: 0.8rem;
}

/* Metric cards */
.metric-card {
    background: #ffffff;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.metric-card .val {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.metric-card .lbl {
    font-size: 0.8rem;
    color: #64748B;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Drift badge */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    font-family: 'Space Mono', monospace;
}
.badge-no    { background: #DCFCE7; color: #16A34A; }
.badge-minor { background: #FEF3C7; color: #D97706; }
.badge-major { background: #FEE2E2; color: #DC2626; }

/* Result row card */
.req-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0D9488;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.req-card.minor { border-left-color: #D97706; }
.req-card.major { border-left-color: #DC2626; }
.req-card .req-id {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #94A3B8;
    margin-bottom: 0.3rem;
}
.req-card .req-text {
    font-size: 0.88rem;
    color: #1E293B;
    margin-bottom: 0.5rem;
    line-height: 1.5;
}
.req-card .score-bar-wrap {
    background: #E2E8F0;
    border-radius: 4px;
    height: 6px;
    margin-top: 0.5rem;
}
.req-card .score-bar {
    height: 6px;
    border-radius: 4px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0D1B2A;
}
section[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] .stTextInput input {
    background: #1B2A4A;
    border: 1px solid #2D4A6A;
    color: #E2E8F0 !important;
    border-radius: 6px;
}
section[data-testid="stSidebar"] .stButton button {
    background: #0D9488;
    color: white !important;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    width: 100%;
    padding: 0.6rem;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: #0F766E;
}

/* Run button */
.stButton > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    transition: background 0.2s;
}
.stButton > button:hover { background: #0F766E; }

/* Section headers */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #0D9488;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #E2E8F0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #F1F5F9;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 6px;
    font-weight: 500;
    color: #64748B;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: #0D9488 !important;
    font-weight: 600;
}

/* Info box */
.info-box {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.88rem;
    color: #1E40AF;
}
.warn-box {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.88rem;
    color: #92400E;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>🔍 SemanticDrift Auditor</h1>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Enter your Groq API key"
    )

    st.markdown("### 🎯 Drift Thresholds")
    no_drift_threshold    = st.slider("No Drift threshold (≥)",    0.50, 0.95, 0.75, 0.01)
    major_drift_threshold = st.slider("Major Drift threshold (<)",  0.30, 0.70, 0.55, 0.01)

    st.markdown("### 🔁 Refinement Iterations")
    num_iterations = st.slider("Number of iterations", 1, 5, 3)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem; color:#64748B; line-height:1.6;">
    <b style="color:#0D9488;">Drift Classification:</b><br>
    🟢 No Drift &nbsp;≥ threshold<br>
    🟡 Minor Drift &nbsp;middle range<br>
    🔴 Major Drift &nbsp;&lt; threshold
    </div>
    """, unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_sbert():
    return SentenceTransformer('all-MiniLM-L6-v2')

def get_groq_client(key):
    return Groq(api_key=key)

def refine_requirement(client, text, iteration_step):
    prompt = f"""As an expert in software requirements engineering, your task is to refine the following software requirement.
Produce only the refined functional requirement statement, ensuring it is clear, concise, and unambiguous.
Your output must contain only the refined requirement text with no numbering, introductory phrases, or explanations.

Original Requirement for refinement (Iteration {iteration_step}):
{text}

Refined Requirement:"""
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return completion.choices[0].message.content.strip()

def get_similarity(model, text1, text2):
    embeddings = model.encode([text1, text2])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(score), 4)

def categorize_drift(score, no_drift_t, major_drift_t):
    if score >= no_drift_t:
        return "No Drift", "Low Risk", "no"
    elif score >= major_drift_t:
        return "Minor Drift", "Medium Risk", "minor"
    else:
        return "Major Drift", "High Risk", "major"

def drift_color(category):
    return {"No Drift": "#16A34A", "Minor Drift": "#D97706", "Major Drift": "#DC2626"}.get(category, "#888")

def make_trend_chart(scores, req_id, no_drift_t, major_drift_t):
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    labels = ['R₀'] + [f'R{i}' for i in range(1, len(scores))]
    x = range(len(scores))

    ax.axhspan(no_drift_t, 1.05, alpha=0.08, color='#16A34A')
    ax.axhspan(major_drift_t, no_drift_t, alpha=0.08, color='#D97706')
    ax.axhspan(0.0, major_drift_t, alpha=0.08, color='#DC2626')

    ax.axhline(y=no_drift_t, color='#16A34A', linestyle='--', linewidth=1, alpha=0.6, label=f'No Drift ({no_drift_t})')
    ax.axhline(y=major_drift_t, color='#DC2626', linestyle='--', linewidth=1, alpha=0.6, label=f'Major Drift ({major_drift_t})')

    ax.plot(x, scores, 'o-', color='#0D9488', linewidth=2, markersize=6, markerfacecolor='white', markeredgewidth=2)

    for i, (xi, yi) in enumerate(zip(x, scores)):
        ax.annotate(f'{yi:.3f}', (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=8, color='#1E293B', fontweight='600')

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('Cosine Similarity', fontsize=9, color='#64748B')
    ax.set_title(f'Req {req_id} — Semantic Stability', fontsize=10, color='#1E293B', fontweight='600', pad=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#E2E8F0')
    ax.spines['bottom'].set_color('#E2E8F0')
    ax.tick_params(colors='#94A3B8')
    ax.legend(fontsize=7, loc='lower left', framealpha=0.8)
    plt.tight_layout()
    return fig

# ── Main input area ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Requirements Input</div>', unsafe_allow_html=True)

default_requirements = """As a User, I want the system to require a 12-character password with at least one special character, so that my account is protected against brute-force attacks.
As a System Admin, I want the API to return a response in under 200ms, so that the user experience remains fluid during high traffic.
As a Healthcare Provider, I want all patient records to be encrypted using the AES-256 standard, so that we comply with data protection laws.
As a Drone Operator, I want the vehicle to initiate a Return to Home sequence if the battery drops below 15%, so that the drone does not crash.
As a Customer, I want the system to automatically delete my browsing cookies exactly 30 days after my last login, so that my data footprint is minimized.
As a Network Engineer, I want the failover server to activate within 5 seconds of a primary failure, so that the system maintains 99.9% uptime.
As a Trader, I want the system to block any purchase order that exceeds 5% of my total portfolio balance, so that I can manage my financial risk.
As an Employee, I want the system to revoke my VPN access if I log in from outside the US or UK, so that company data stays within approved regions.
As a Developer, I want the system to spin up a new instance when CPU utilization hits 80% for 2 minutes, so that the app does not lag.
As a User, I want the system to lock my account for 30 minutes after 5 failed login attempts, so that unauthorized access is prevented.
As a Data Officer, I want the system to purge all of a user's personal data within 72 hours of a deletion request, so that we meet GDPR requirements.
As a Patient, I want my wearable to vibrate every 4 hours, so that I am reminded to take my heart medication on time.
As a Homeowner, I want the thermostat to drop to 62 degrees Fahrenheit automatically when I arm the security system, so that I can save on energy costs.
As a Database Admin, I want the system to perform a full backup every Sunday at 02:00 AM UTC, so that we have a recovery point for the week.
As a Visually Impaired User, I want the interface to maintain a contrast ratio of at least 4.5:1, so that I can read the text clearly.
As a Researcher, I want new uploads to be indexed and searchable within 60 seconds, so that I can work with the most current data.
As a Warehouse Manager, I want an error flag if the weight sensor deviates by more than 0.5kg, so that shipping accuracy is maintained.
As a Customer, I want a 10% discount applied automatically only if my cart total is $100 or more, so that I am rewarded for larger purchases.
As a Facility Manager, I want an alarm if the server room stays above 80 degrees Fahrenheit for 10 minutes, so that the hardware does not overheat.
As a Citizen, I want the system to match my photo against my ID with 99% confidence, so that my identity is verified securely.
As a Player, I want the server to disconnect any user with a latency exceeding 150ms, so that the game remains fair for everyone.
As a Banking User, I want the system to log me out after 3 minutes of inactivity, so that my financial data is not exposed if I leave my desk.
As a Developer, I want a circuit-breaker to trip if an external API fails 3 times in a row, so that our internal services stay stable.
As a Compliance Officer, I want an immutable log of all admin actions stored for 7 years, so that we can pass regulatory audits.
As a Manager, I want requests to escalate to the Director if unacted upon for 48 hours, so that business processes are not delayed.
As a User, I want things to work well, so that I am happy with the system.
As a Manager, I want the system to be fast, so that people can use it easily.
As a Developer, I want the code to be good, so that it runs without problems.
As an Admin, I want data to be safe, so that nothing goes wrong.
As a Customer, I want my experience to be smooth, so that I keep using the product."""

req_input = st.text_area(
    "Enter one requirement per line:",
    value=default_requirements,
    height=220,
    label_visibility="collapsed"
)

requirements = [r.strip() for r in req_input.strip().split('\n') if r.strip()]
st.caption(f"📊 {len(requirements)} requirements loaded")

col_run1, col_run2, col_run3 = st.columns([1, 2, 1])
with col_run2:
    run_button = st.button("🚀 Run Semantic Drift Analysis", use_container_width=True)

# ── Run analysis ──────────────────────────────────────────────────────────────
if run_button:
    if not api_key:
        st.markdown('<div class="warn-box">⚠️ Please enter your Groq API key in the sidebar before running.</div>', unsafe_allow_html=True)
        st.stop()

    if not requirements:
        st.markdown('<div class="warn-box">⚠️ Please enter at least one requirement.</div>', unsafe_allow_html=True)
        st.stop()

    client = get_groq_client(api_key)

    with st.spinner("Loading SBERT model..."):
        sbert = load_sbert()

    st.markdown("---")
    st.markdown('<div class="section-title">⚙️ Processing Requirements</div>', unsafe_allow_html=True)

    progress_bar = st.progress(0)
    status_text  = st.empty()

    results = []
    all_scores = []

    for idx, req in enumerate(requirements):
        status_text.markdown(f"**Processing requirement {idx+1}/{len(requirements)}:** _{req[:80]}..._" if len(req) > 80 else f"**Processing {idx+1}/{len(requirements)}:** _{req}_")

        history = [req]
        scores  = [1.0]
        current = req

        for i in range(1, num_iterations + 1):
            refined = refine_requirement(client, current, i)
            score   = get_similarity(sbert, req, refined)
            history.append(refined)
            scores.append(score)
            current = refined

        final_score = scores[-1]
        drift_label, risk_level, drift_class = categorize_drift(final_score, no_drift_threshold, major_drift_threshold)

        results.append({
            "ID": idx + 1,
            "Original (R₀)": history[0],
            "Refined (R₁)": history[1],
            "Refined (R₂)": history[2] if num_iterations >= 2 else "N/A",
            "Final Refined (R₃)": history[num_iterations],
            "Similarity Score": final_score,
            "Drift Category": drift_label,
            "Risk Level": risk_level,
            "_class": drift_class,
            "_scores": scores
        })
        all_scores.append(final_score)
        progress_bar.progress((idx + 1) / len(requirements))

    status_text.markdown("✅ **Analysis complete!**")
    st.session_state['results'] = results
    st.session_state['all_scores'] = all_scores
    st.session_state['thresholds'] = (no_drift_threshold, major_drift_threshold)

# ── Display results ────────────────────────────────────────────────────────────
if 'results' in st.session_state:
    results   = st.session_state['results']
    all_scores = st.session_state['all_scores']
    no_t, maj_t = st.session_state['thresholds']

    no_drift_count    = sum(1 for r in results if r['Drift Category'] == 'No Drift')
    minor_drift_count = sum(1 for r in results if r['Drift Category'] == 'Minor Drift')
    major_drift_count = sum(1 for r in results if r['Drift Category'] == 'Major Drift')
    avg_score         = np.mean(all_scores)
    avg_decay         = 1.0 - avg_score

    st.markdown("---")
    st.markdown('<div class="section-title">📊 Summary Dashboard</div>', unsafe_allow_html=True)

    # Metric cards
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#0D9488">{len(results)}</div><div class="lbl">Total Req.</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#16A34A">{no_drift_count}</div><div class="lbl">No Drift</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#D97706">{minor_drift_count}</div><div class="lbl">Minor Drift</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#DC2626">{major_drift_count}</div><div class="lbl">Major Drift</div></div>', unsafe_allow_html=True)
    with m5:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#1B2A4A">{avg_score:.3f}</div><div class="lbl">Avg Similarity</div></div>', unsafe_allow_html=True)
    with m6:
        st.markdown(f'<div class="metric-card"><div class="val" style="color:#7C3AED">{avg_decay:.3f}</div><div class="lbl">Avg Decay</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📋 All Results", "📈 Trend Graphs", "🔴 Flagged Cases", "📥 Export"])

    # TAB 1 — All results
    with tab1:
        st.markdown('<div class="section-title">All Requirements — Drift Audit</div>', unsafe_allow_html=True)

        filter_col1, filter_col2 = st.columns([2, 1])
        with filter_col1:
            search = st.text_input("🔍 Search requirements", placeholder="Type to filter...")
        with filter_col2:
            filter_drift = st.selectbox("Filter by drift", ["All", "No Drift", "Minor Drift", "Major Drift"])

        filtered = results
        if search:
            filtered = [r for r in filtered if search.lower() in r['Original (R₀)'].lower()]
        if filter_drift != "All":
            filtered = [r for r in filtered if r['Drift Category'] == filter_drift]

        for r in filtered:
            score_pct = int(r['Similarity Score'] * 100)
            bar_color = drift_color(r['Drift Category'])
            badge_class = f"badge-{r['_class']}"
            card_class  = f"req-card {r['_class']}"

            st.markdown(f"""
            <div class="{card_class}">
                <div class="req-id">REQ-{r['ID']:02d}</div>
                <div class="req-text">{r['Original (R₀)']}</div>
                <div style="display:flex; align-items:center; gap:10px; margin-top:6px;">
                    <span class="badge {badge_class}">{r['Drift Category']}</span>
                    <span style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#64748B;">
                        Score: {r['Similarity Score']:.4f}
                    </span>
                    <span style="font-size:0.8rem; color:#94A3B8;">{r['Risk Level']}</span>
                </div>
                <div class="score-bar-wrap">
                    <div class="score-bar" style="width:{score_pct}%; background:{bar_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"📄 View refined versions — REQ-{r['ID']:02d}"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Original (R₀)**")
                    st.info(r['Original (R₀)'])
                    st.markdown("**Refined R₂**")
                    st.info(r['Refined (R₂)'])
                with c2:
                    st.markdown("**Refined R₁**")
                    st.info(r['Refined (R₁)'])
                    st.markdown("**Final Refined R₃**")
                    st.info(r['Final Refined (R₃)'])

    # TAB 2 — Trend graphs
    with tab2:
        st.markdown('<div class="section-title">Semantic Stability Trend Graphs</div>', unsafe_allow_html=True)
        st.caption("Each graph shows cosine similarity from R₀ (baseline=1.0) through each refinement iteration.")

        cols_per_row = 3
        rows = [results[i:i+cols_per_row] for i in range(0, len(results), cols_per_row)]

        for row in rows:
            cols = st.columns(cols_per_row)
            for col, r in zip(cols, row):
                with col:
                    fig = make_trend_chart(r['_scores'], r['ID'], no_t, maj_t)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

    # TAB 3 — Flagged cases
    with tab3:
        st.markdown('<div class="section-title">Flagged Requirements — Review Queue</div>', unsafe_allow_html=True)

        flagged = [r for r in results if r['Drift Category'] in ['Minor Drift', 'Major Drift']]

        if not flagged:
            st.markdown('<div class="info-box">✅ No requirements were flagged for drift. All requirements passed the stability threshold.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="warn-box">⚠️ <b>{len(flagged)} requirement(s)</b> flagged for manual review. Check each for constraint omission, scope expansion, or ambiguity introduction.</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            for r in flagged:
                color = "#DC2626" if r['Drift Category'] == 'Major Drift' else "#D97706"
                st.markdown(f"""
                <div style="border:1px solid {color}; border-left:5px solid {color};
                     border-radius:8px; padding:1rem 1.2rem; margin-bottom:1rem; background:#FAFAFA;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                        <span style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#94A3B8;">REQ-{r['ID']:02d}</span>
                        <span style="font-family:'Space Mono',monospace; font-size:0.85rem; font-weight:700; color:{color};">
                            {r['Drift Category']} · {r['Similarity Score']:.4f}
                        </span>
                    </div>
                    <div style="font-size:0.88rem; color:#374151; margin-bottom:0.5rem;"><b>Original:</b> {r['Original (R₀)']}</div>
                    <div style="font-size:0.88rem; color:#374151;"><b>Final Refined:</b> {r['Final Refined (R₃)']}</div>
                </div>
                """, unsafe_allow_html=True)

                drift_type = st.selectbox(
                    f"Drift type for REQ-{r['ID']:02d}",
                    ["-- Select drift type --", "Constraint Omission", "Scope Expansion", "Ambiguity Introduction", "Multiple Types"],
                    key=f"dtype_{r['ID']}"
                )

    # TAB 4 — Export
    with tab4:
        st.markdown('<div class="section-title">Export Results</div>', unsafe_allow_html=True)

        df_export = pd.DataFrame([{
            "ID": r["ID"],
            "Original (R₀)": r["Original (R₀)"],
            "Refined (R₁)": r["Refined (R₁)"],
            "Refined (R₂)": r["Refined (R₂)"],
            "Final Refined (R₃)": r["Final Refined (R₃)"],
            "Similarity Score": r["Similarity Score"],
            "Drift Category": r["Drift Category"],
            "Risk Level": r["Risk Level"]
        } for r in results])

        st.dataframe(df_export, use_container_width=True, height=300)

        csv = df_export.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Full Audit Report (CSV)",
            data=csv,
            file_name="semantic_drift_audit_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Summary Statistics**")
        summary_df = pd.DataFrame({
            "Metric": ["Total Requirements", "No Drift", "Minor Drift", "Major Drift", "Average Similarity Score", "Average Decay Rate"],
            "Value": [len(results), no_drift_count, minor_drift_count, major_drift_count, f"{avg_score:.4f}", f"{avg_decay:.4f}"]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding:3rem 0; color:#94A3B8;">
        <div style="font-size:3rem; margin-bottom:1rem;">🔍</div>
        <div style="font-family:'Space Mono',monospace; font-size:1rem; color:#64748B; margin-bottom:0.5rem;">
            Ready to analyze
        </div>
        <div style="font-size:0.88rem;">
            Enter your Groq API key in the sidebar, review the requirements above, and click Run.
        </div>
    </div>
    """, unsafe_allow_html=True)
