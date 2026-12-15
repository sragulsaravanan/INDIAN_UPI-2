import os
import re
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import streamlit as st

# Optional Gemini support. The app remains functional without it.
try:
    from google import genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="UPI Shield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

BINARY_VECTORIZER = MODEL_DIR / "word_tfidf_final.joblib"
BINARY_PA = MODEL_DIR / "passive_aggressive_final.joblib"
BINARY_EXTRA = MODEL_DIR / "extra_trees_final.joblib"

SCAM_VECTORIZER = MODEL_DIR / "scam_type_tfidf_final.joblib"
SCAM_PA = MODEL_DIR / "scam_type_passive_aggressive_final.joblib"
SCAM_EXTRA = MODEL_DIR / "scam_type_extra_trees_final.joblib"

URGENCY_VECTORIZER = MODEL_DIR / "urgency_tfidf_final.joblib"
URGENCY_PA = MODEL_DIR / "urgency_passive_aggressive_final.joblib"
URGENCY_EXTRA = MODEL_DIR / "urgency_extra_trees_final.joblib"

# -----------------------------------------------------------------------------
# Theme / CSS
# -----------------------------------------------------------------------------
CUSTOM_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #07111f;
    --panel: rgba(14, 28, 48, 0.82);
    --panel2: rgba(19, 38, 63, 0.82);
    --line: rgba(148, 163, 184, 0.18);
    --text: #edf5ff;
    --muted: #93a4ba;
    --cyan: #48d9ff;
    --blue: #6b7cff;
    --green: #48e09a;
    --amber: #ffc857;
    --red: #ff6b7a;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(72,217,255,.10), transparent 28%),
        radial-gradient(circle at 88% 14%, rgba(107,124,255,.13), transparent 26%),
        linear-gradient(135deg, #050b14 0%, #07111f 42%, #0a1525 100%);
    color: var(--text);
}

[data-testid="stHeader"] { background: transparent; }

.block-container {
    max-width: 1320px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}

.hero {
    border: 1px solid var(--line);
    border-radius: 28px;
    padding: 30px 34px;
    background:
        linear-gradient(135deg, rgba(15,31,52,.92), rgba(7,18,31,.88));
    box-shadow: 0 24px 80px rgba(0,0,0,.28);
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -100px;
    top: -100px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(72,217,255,.18), transparent 65%);
}

.brand {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 8px;
}

.brand-mark {
    width: 48px;
    height: 48px;
    border-radius: 15px;
    display:flex;
    align-items:center;
    justify-content:center;
    background: linear-gradient(135deg, #2dd4bf, #4f46e5);
    box-shadow: 0 10px 30px rgba(79,70,229,.28);
    font-size: 24px;
}

.brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.5px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4vw, 52px);
    line-height: 1.02;
    font-weight: 700;
    letter-spacing: -1.8px;
    margin: 16px 0 10px;
}

.gradient-text {
    background: linear-gradient(90deg, #62e7ff, #8b8cff 55%, #71f2b8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: var(--muted);
    max-width: 760px;
    font-size: 15px;
    line-height: 1.65;
}

.pill-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }

.pill {
    border: 1px solid var(--line);
    background: rgba(255,255,255,.035);
    color: #c8d8ec;
    border-radius: 999px;
    padding: 7px 11px;
    font-size: 12px;
}

.section-label {
    margin: 26px 0 10px;
    color: #9eb0c9;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    font-weight: 700;
}

.card {
    border: 1px solid var(--line);
    border-radius: 20px;
    background: var(--panel);
    padding: 18px;
    box-shadow: 0 14px 40px rgba(0,0,0,.18);
}

.stat-grid {
    display:grid;
    grid-template-columns: repeat(4, minmax(0,1fr));
    gap:12px;
}

.stat {
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 16px 17px;
    background: rgba(255,255,255,.025);
}

.stat-label { color: var(--muted); font-size: 12px; }
.stat-value { font-family:'Space Grotesk'; font-size: 26px; font-weight:700; margin-top:4px; }
.stat-note { color:#8294aa; font-size:11px; margin-top:2px; }

.result-card {
    border-radius: 24px;
    padding: 22px;
    margin-top: 16px;
    border: 1px solid var(--line);
    box-shadow: 0 22px 60px rgba(0,0,0,.25);
}

.result-scam {
    background: linear-gradient(135deg, rgba(255,107,122,.12), rgba(255,107,122,.035));
    border-color: rgba(255,107,122,.28);
}

.result-safe {
    background: linear-gradient(135deg, rgba(72,224,154,.12), rgba(72,224,154,.035));
    border-color: rgba(72,224,154,.28);
}

.result-title { font-family:'Space Grotesk'; font-size: 34px; font-weight:700; }
.result-caption { color:var(--muted); font-size:13px; margin-top:2px; }

.badge {
    display:inline-flex;
    align-items:center;
    gap:8px;
    border-radius:999px;
    padding:7px 12px;
    font-weight:700;
    font-size:12px;
}

.badge-scam { background:rgba(255,107,122,.13); color:#ff9aa5; border:1px solid rgba(255,107,122,.24); }
.badge-safe { background:rgba(72,224,154,.13); color:#79efbb; border:1px solid rgba(72,224,154,.24); }

.evidence-chip {
    display:inline-block;
    margin:4px 4px 0 0;
    padding:7px 10px;
    border-radius:10px;
    background:rgba(72,217,255,.06);
    border:1px solid rgba(72,217,255,.16);
    color:#bdefff;
    font-size:12px;
}

.mini-title { color:#d8e5f4; font-weight:700; font-size:13px; margin-bottom:8px; }
.muted { color:var(--muted); }

footer { visibility:hidden; }

@media (max-width: 900px) {
    .stat-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    paths = [
        BINARY_VECTORIZER, BINARY_PA, BINARY_EXTRA,
        SCAM_VECTORIZER, SCAM_PA, SCAM_EXTRA,
        URGENCY_VECTORIZER, URGENCY_PA, URGENCY_EXTRA,
    ]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n" + "\n".join(missing)
        )

    return {
        "binary_vectorizer": joblib.load(BINARY_VECTORIZER),
        "binary_pa": joblib.load(BINARY_PA),
        "binary_extra": joblib.load(BINARY_EXTRA),
        "scam_vectorizer": joblib.load(SCAM_VECTORIZER),
        "scam_pa": joblib.load(SCAM_PA),
        "scam_extra": joblib.load(SCAM_EXTRA),
        "urgency_vectorizer": joblib.load(URGENCY_VECTORIZER),
        "urgency_pa": joblib.load(URGENCY_PA),
        "urgency_extra": joblib.load(URGENCY_EXTRA),
    }


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'\b\d{7,15}\b', ' NUMBER ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def evidence_extract(message: str) -> List[str]:
    msg = message.lower()
    found = []
    patterns = [
        ("OTP / PIN request", r'\botp\b|\bpin\b|one[- ]time password'),
        ("KYC / verification", r'\bkyc\b|verify your (account|identity)|verification'),
        ("UPI / payment action", r'\bupi\b|pay(?:ment)?|transfer|debit|credited|collect request'),
        ("QR code reference", r'\bqr\b|qr code|scan (the|a) qr'),
        ("External link", r'https?://|www\.|bit\.ly|tinyurl|\.com/|\.in/'),
        ("Urgent language", r'urgent|immediately|act now|within \d+ (minutes?|hours?)|expires?'),
        ("Reward / cashback", r'cashback|reward|prize|bonus|gift|win|refund'),
        ("Credential request", r'password|login|user ?id|cvv|card number|secret'),
        ("Impersonation cue", r'official|bank officer|customer care|support team|police|rbi'),
    ]
    for label, pattern in patterns:
        if re.search(pattern, msg):
            found.append(label)
    return found


def predict_binary(message: str, models: Dict):
    cleaned = clean_text(message)
    X = models["binary_vectorizer"].transform([cleaned])
    pa_pred = models["binary_pa"].predict(X)[0]
    extra_pred = models["binary_extra"].predict(X)[0]
    hybrid = "SCAM" if (pa_pred == "SCAM" or extra_pred == "SCAM") else "GENUINE"
    return hybrid, pa_pred, extra_pred


def predict_secondary(message: str, models: Dict):
    cleaned = clean_text(message)

    # Scam type
    X_scam = models["scam_vectorizer"].transform([cleaned])
    scam_pa_prob = models["scam_pa"].predict_proba(X_scam)[0]
    scam_extra_prob = models["scam_extra"].predict_proba(X_scam)[0]
    scam_prob = 0.5 * scam_pa_prob + 0.5 * scam_extra_prob
    scam_classes = models["scam_pa"].classes_
    scam_type = scam_classes[int(np.argmax(scam_prob))]
    scam_conf = float(np.max(scam_prob))

    # Urgency
    X_urg = models["urgency_vectorizer"].transform([cleaned])
    urg_pa_prob = models["urgency_pa"].predict_proba(X_urg)[0]
    urg_extra_prob = models["urgency_extra"].predict_proba(X_urg)[0]
    urg_prob = 0.5 * urg_pa_prob + 0.5 * urg_extra_prob
    urg_classes = models["urgency_pa"].classes_
    urgency = urg_classes[int(np.argmax(urg_prob))]
    urg_conf = float(np.max(urg_prob))

    return scam_type, scam_conf, urgency, urg_conf


def gemini_explanation(message: str, status: str, scam_type: str, urgency: str, evidence: List[str], api_key: str):
    if not GEMINI_AVAILABLE or not api_key:
        return None

    try:
        client = genai.Client(api_key=api_key)
        prompt = f"""
You are an explainability layer for an Indian UPI scam SMS detector.
Do not change or override the machine-learning result.
Explain the result only from the supplied evidence.

ML result: {status}
Scam type: {scam_type}
Urgency: {urgency}
Detected evidence: {', '.join(evidence) if evidence else 'None'}

Message:
{message}

Write 2-4 concise sentences for an end user. Do not invent facts, links,
financial amounts, sender identities, or threats that are not present.
"""
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        return getattr(response, "text", None)
    except Exception as exc:
        return f"Gemini explanation unavailable: {exc}"


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ UPI Shield AI")
    st.caption("Professional UPI scam message analysis")

    st.markdown("---")
    st.markdown("**Detection engine**")
    st.write("Passive-Aggressive + Extra Trees")
    st.markdown("**Feature layer**")
    st.write("Word-level TF-IDF")
    st.markdown("**Explainability**")
    st.write("Evidence extraction + optional Gemini")

    st.markdown("---")
    st.markdown("**Final binary test performance**")
    st.metric("Accuracy", "97.84%")
    st.metric("Macro F1", "96.40%")

    gemini_key = st.text_input(
        "Gemini API key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Used only to generate a human-readable explanation. It never overrides the ML result.",
    )

    if gemini_key:
        st.success("Gemini explanation layer enabled")
    else:
        st.info("Gemini is optional. The app works with the ML + evidence pipeline alone.")

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
    <div class="brand">
        <div class="brand-mark">🛡️</div>
        <div class="brand-title">UPI Shield AI</div>
    </div>
    <div class="hero-title">Detect the message.<br><span class="gradient-text">Understand the risk.</span></div>
    <div class="hero-sub">
        AI-assisted screening for Indian UPI, banking and digital-payment messages.
        The system combines a trained hybrid detector with scam-type prediction,
        urgency assessment and evidence-based explanation.
    </div>
    <div class="pill-row">
        <span class="pill">Hybrid ML</span>
        <span class="pill">UPI / Banking</span>
        <span class="pill">Scam Type</span>
        <span class="pill">Urgency</span>
        <span class="pill">Evidence Grounded</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Load models
# -----------------------------------------------------------------------------
try:
    models = load_models()
except Exception as exc:
    st.error("The website cannot load the new model package yet.")
    st.code(str(exc))
    st.info(
        "Create a 'models' folder beside app.py and place the 9 .joblib files there."
    )
    st.stop()

# -----------------------------------------------------------------------------
# Input area
# -----------------------------------------------------------------------------
st.markdown('<div class="section-label">Live analysis</div>', unsafe_allow_html=True)

col_input, col_info = st.columns([1.6, 0.8], gap="large")

with col_input:
    message = st.text_area(
        "Paste the SMS message",
        height=190,
        placeholder=(
            "Example: Your UPI account will be blocked today. Verify your KYC immediately "
            "using the link below..."
        ),
        label_visibility="visible",
    )

    analyze = st.button(
        "🔍 Analyze message",
        type="primary",
        use_container_width=True,
    )

with col_info:
    st.markdown(
        """
<div class="card">
<div class="mini-title">How the system works</div>
<div class="muted" style="line-height:1.65;font-size:13px">
<b>1.</b> Clean and vectorize the message.<br>
<b>2.</b> Hybrid model checks SCAM vs GENUINE.<br>
<b>3.</b> If SCAM, classify type and urgency.<br>
<b>4.</b> Extract suspicious evidence.<br>
<b>5.</b> Optional Gemini explains only the detected evidence.
</div>
</div>
""",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Analysis
# -----------------------------------------------------------------------------
if analyze:
    if not message.strip():
        st.warning("Please paste an SMS message first.")
    else:
        with st.spinner("Analyzing message with the hybrid pipeline..."):
            status, pa_status, extra_status = predict_binary(message, models)
            evidence = evidence_extract(message)

            scam_type = "—"
            scam_conf = 0.0
            urgency = "—"
            urgency_conf = 0.0
            explanation = None

            if status == "SCAM":
                scam_type, scam_conf, urgency, urgency_conf = predict_secondary(message, models)
                explanation = gemini_explanation(
                    message,
                    status,
                    scam_type,
                    urgency,
                    evidence,
                    gemini_key,
                )
            else:
                explanation = gemini_explanation(
                    message,
                    status,
                    "Not applicable",
                    "Not applicable",
                    evidence,
                    gemini_key,
                )

        if status == "SCAM":
            st.markdown(
                f"""
<div class="result-card result-scam">
    <span class="badge badge-scam">● HIGH RISK SIGNAL</span>
    <div class="result-title">SCAM DETECTED</div>
    <div class="result-caption">The hybrid detector flagged this message because at least one model predicted SCAM.</div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
<div class="result-card result-safe">
    <span class="badge badge-safe">● NO SCAM SIGNAL</span>
    <div class="result-title">GENUINE</div>
    <div class="result-caption">Neither hybrid component predicted SCAM for this message.</div>
</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-label">Decision overview</div>', unsafe_allow_html=True)

        metric_cols = st.columns(4)
        metric_cols[0].metric("Final decision", status)
        metric_cols[1].metric("Scam type", scam_type)
        metric_cols[2].metric("Urgency", urgency)
        metric_cols[3].metric(
            "Type confidence",
            f"{scam_conf * 100:.1f}%" if status == "SCAM" else "—",
        )

        st.markdown('<div class="section-label">Model agreement</div>', unsafe_allow_html=True)
        agree_cols = st.columns(2)
        agree_cols[0].metric("Passive-Aggressive", pa_status)
        agree_cols[1].metric("Extra Trees", extra_status)

        left, right = st.columns(2, gap="large")

        with left:
            st.markdown('<div class="section-label">Detected evidence</div>', unsafe_allow_html=True)
            if evidence:
                chips = "".join(
                    f'<span class="evidence-chip">{e}</span>'
                    for e in evidence
                )
                st.markdown(
                    f'<div class="card">{chips}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="card muted">No predefined suspicious evidence indicators were detected.</div>',
                    unsafe_allow_html=True,
                )

        with right:
            st.markdown('<div class="section-label">Explainability</div>', unsafe_allow_html=True)
            if explanation:
                st.markdown(
                    f'<div class="card" style="line-height:1.7;color:#d7e5f3">{explanation}</div>',
                    unsafe_allow_html=True,
                )
            else:
                fallback = (
                    "The result is produced by the machine-learning pipeline. "
                    "The evidence layer identifies suspicious cues; it does not override the classifier."
                )
                st.markdown(
                    f'<div class="card" style="line-height:1.7;color:#d7e5f3">{fallback}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="section-label">Message reviewed</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card muted" style="white-space:pre-wrap;line-height:1.6">{message}</div>',
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# Footer / model transparency
# -----------------------------------------------------------------------------
st.markdown('<div class="section-label">Model transparency</div>', unsafe_allow_html=True)
st.markdown(
    """
<div class="stat-grid">
  <div class="stat">
    <div class="stat-label">Binary test accuracy</div>
    <div class="stat-value">97.84%</div>
    <div class="stat-note">741 held-out messages</div>
  </div>
  <div class="stat">
    <div class="stat-label">Binary Macro F1</div>
    <div class="stat-value">96.40%</div>
    <div class="stat-note">final hybrid detector</div>
  </div>
  <div class="stat">
    <div class="stat-label">Scam type Macro F1</div>
    <div class="stat-value">96.32%</div>
    <div class="stat-note">136 held-out scam messages</div>
  </div>
  <div class="stat">
    <div class="stat-label">Urgency Macro F1</div>
    <div class="stat-value">76.30%</div>
    <div class="stat-note">HIGH / MEDIUM / LOW retained</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.caption(
    "UPI Shield AI • Hybrid ML + evidence-grounded explainability • Research prototype"
)
