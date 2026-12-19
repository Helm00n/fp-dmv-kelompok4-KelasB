import json
import math
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Simulasi Risiko Stroke — FP DMV Kelompok 4 ITS",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "stroke_model.joblib")
META_PATH = os.path.join(BASE_DIR, "artifacts", "model_metadata.json")
SUMMARY_PATH = os.path.join(BASE_DIR, "output_modeling", "metrics_summary.json")
DATA_PATH = os.path.join(BASE_DIR, "stroke_clean.xlsx")
EDA_DIR = os.path.join(BASE_DIR, "output_eda")
MOD_DIR = os.path.join(BASE_DIR, "output_modeling")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_clean_data():
    return pd.read_excel(DATA_PATH)


model = load_model()
meta = load_json(META_PATH)
summary = load_json(SUMMARY_PATH)
df_clean = load_clean_data()


# ==============================================================================
# LIVE PER-PATIENT TREESHAP (NATIVE XGBOOST PRED_CONTRIBS — ZERO EXTRA DEPS)
# ==============================================================================
FEATURE_LABELS = {
    "age": "Usia",
    "avg_glucose_level": "Kadar Glukosa",
    "bmi": "Indeks Massa Tubuh (BMI)",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit Jantung",
    "ever_married": "Status Pernikahan",
    "work_type": "Tipe Pekerjaan",
    "smoking_status": "Status Merokok",
}


def compute_live_shap(pipe, row_df):
    """Aggregate native XGBoost TreeSHAP values back to the 8 original features."""
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    Xt = prep.transform(row_df)
    raw_names = [n.split("__")[-1] for n in prep.get_feature_names_out()]
    contribs = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1]

    grouped = {k: 0.0 for k in FEATURE_LABELS}
    for fname, val in zip(raw_names, contribs):
        matched = None
        for base_k in FEATURE_LABELS:
            if fname == base_k or fname.startswith(base_k + "_"):
                matched = base_k
                break
        if matched:
            grouped[matched] += float(val)

    ranked = sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)
    return ranked


def render_svg_gauge(prob_pct, th_pct, is_high):
    """Clean clinical semi-circle SVG gauge with active threshold notch."""
    cx, cy, r = 140, 128, 98
    arc_len = math.pi * r
    p_clamped = min(max(prob_pct, 0.0), 100.0)
    fill_len = (p_clamped / 100.0) * arc_len
    arc_color = "#B91C1C" if is_high else "#233D80"

    # Threshold marker angle (pi = left 0%, 0 = right 100%)
    th_clamped = min(max(th_pct, 1.0), 99.0)
    angle = math.pi * (1.0 - th_clamped / 100.0)
    x1 = cx + (r - 12) * math.cos(angle)
    y1 = cy - (r - 12) * math.sin(angle)
    x2 = cx + (r + 12) * math.cos(angle)
    y2 = cy - (r + 12) * math.sin(angle)

    return (
        f'<svg viewBox="0 0 280 152" width="100%" style="max-width:280px;display:block;margin:0.2rem auto 0 auto;">'
        f'<path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}" fill="none" stroke="#E2E8F0" stroke-width="15" stroke-linecap="round"/>'
        f'<path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}" fill="none" stroke="{arc_color}" stroke-width="15" stroke-linecap="round" stroke-dasharray="{fill_len:.2f} {arc_len:.2f}"/>'
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#D97706" stroke-width="3.2" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy - 26}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="34" font-weight="600" fill="{arc_color}">{prob_pct:.1f}</text>'
        f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" font-family="Work Sans, sans-serif" font-size="11" font-weight="600" fill="#64748B">SKOR RISIKO RELATIF (0–100)</text>'
        f'<text x="{cx - r}" y="{cy + 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#94A3B8">0</text>'
        f'<text x="{cx}" y="{cy + 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" fill="#B45309">Batas: {th_pct:.1f}</text>'
        f'<text x="{cx + r}" y="{cy + 18}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#94A3B8">100</text>'
        f'</svg>'
    )


def bmi_tag(val):
    if val < 18.5:
        return "Underweight", "#1652A8", "#EEF4FF"
    if val < 25.0:
        return "Normal", "#166534", "#ECFDF5"
    if val < 30.0:
        return "Overweight", "#9A5B00", "#FEF9E7"
    return "Obesitas", "#991B1B", "#FEF2F2"


def glucose_tag(val):
    if val < 100:
        return "Normal", "#166534", "#ECFDF5"
    if val < 126:
        return "Menengah", "#9A5B00", "#FEF9E7"
    return "Tinggi", "#991B1B", "#FEF2F2"


# ==============================================================================
# DESIGN SYSTEM — CLINICAL CDSS + OFFICIAL ITS ACADEMIC LIGHT THEME
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Work+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Work Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1E293B;
    }
    .stApp { background-color: #F4F7FB; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1260px;
    }

    ::selection { background: #DCE7FA; color: #233D80; }

    /* Institutional Header */
    .its-header {
        background: #233D80;
        color: #FFFFFF;
        padding: 1.25rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .its-brand {
        display: flex;
        align-items: center;
        gap: 0.95rem;
    }
    .its-mark {
        width: 42px;
        height: 42px;
        border-radius: 9px;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .its-header h1 {
        color: #FFFFFF !important;
        font-size: 1.48rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .its-header p {
        color: #CBD9F4;
        font-size: 0.88rem;
        margin: 0.25rem 0 0 0;
    }
    .its-badge {
        background: rgba(246, 197, 0, 0.14);
        border: 1px solid rgba(246, 197, 0, 0.45);
        color: #F6C500;
        padding: 0.4rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Clean Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.8rem;
        border-bottom: 1px solid #CBD5E1;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 0.2rem;
        font-size: 0.96rem;
        font-weight: 600;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #233D80 !important;
        border-bottom-color: #233D80 !important;
    }

    /* Form group headings */
    .sec-head {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #1652A8;
        margin: 0.9rem 0 0.55rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .sec-head-first { margin-top: 0.1rem; }

    .inline-tag {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.4rem;
        vertical-align: middle;
    }

    /* Result panel */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .status-pill {
        display: inline-block;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .status-high { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .status-low  { background: #ECFDF5; color: #166534; border: 1px solid #A7F3D0; }

    /* 3-Threshold Decision Matrix */
    .th-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.5rem;
        margin: 0.9rem 0 1.1rem 0;
    }
    .th-cell {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.55rem 0.6rem;
        text-align: center;
        background: #F8FAFC;
    }
    .th-cell-active {
        border-color: #233D80;
        background: #EEF4FF;
    }
    .th-name { font-size: 0.72rem; font-weight: 600; color: #475569; }
    .th-val  { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #64748B; }
    .th-res-hi { font-size: 0.75rem; font-weight: 700; color: #991B1B; margin-top: 0.2rem; }
    .th-res-lo { font-size: 0.75rem; font-weight: 700; color: #166534; margin-top: 0.2rem; }

    /* Live XAI Diverging Bar */
    .xai-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #233D80;
        margin: 1rem 0 0.2rem 0;
        padding-top: 0.85rem;
        border-top: 1px solid #E2E8F0;
    }
    .xai-sub { font-size: 0.76rem; color: #64748B; margin-bottom: 0.65rem; }
    .xai-row {
        display: grid;
        grid-template-columns: 1.15fr 1.25fr 0.45fr;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.42rem;
        font-size: 0.8rem;
    }
    .xai-fname { color: #1E293B; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .xai-bar-wrap {
        display: grid;
        grid-template-columns: 1fr 1px 1fr;
        align-items: center;
        height: 12px;
        background: #F1F5F9;
        border-radius: 4px;
        overflow: hidden;
    }
    .xai-neg-side { display: flex; justify-content: flex-end; height: 100%; }
    .xai-pos-side { display: flex; justify-content: flex-start; height: 100%; }
    .xai-axis { background: #94A3B8; height: 100%; }
    .xai-neg-bar { background: #1652A8; height: 100%; border-radius: 3px 0 0 3px; }
    .xai-pos-bar { background: #B91C1C; height: 100%; border-radius: 0 3px 3px 0; }
    .xai-num {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.74rem;
        text-align: right;
        font-weight: 600;
    }

    /* Stat Strip */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.9rem;
        margin: 0.8rem 0 1.3rem 0;
    }
    .stat-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
    }
    .stat-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        font-weight: 600;
        color: #233D80;
    }
    .stat-lbl { font-size: 0.82rem; color: #475569; margin-top: 0.2rem; }

    /* Disclaimer */
    .disclaimer {
        background: #FEF9E7;
        border: 1px solid #F3D97E;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        font-size: 0.8rem;
        color: #714500;
        line-height: 1.45;
        margin-top: 0.95rem;
    }
    .info-banner {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.5;
        margin-bottom: 1.1rem;
    }
    .stDataFrame { font-variant-numeric: tabular-nums; }

    /* ====================================================================== */
    /* RESPONSIVE MOBILE & TABLET LAYOUT (<= 768px)                           */
    /* ====================================================================== */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 2.6rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2rem !important;
        }
        .its-header {
            flex-direction: column;
            align-items: flex-start;
            padding: 1rem 1.15rem;
            gap: 0.7rem;
        }
        .its-brand {
            align-items: flex-start;
            gap: 0.75rem;
        }
        .its-mark {
            width: 36px;
            height: 36px;
        }
        .its-header h1 {
            font-size: 1.22rem !important;
        }
        .its-header p {
            font-size: 0.8rem;
            line-height: 1.4;
        }
        .its-badge {
            font-size: 0.74rem;
            padding: 0.28rem 0.7rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.9rem;
            overflow-x: auto;
            flex-wrap: nowrap;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.86rem;
            white-space: nowrap;
        }
        .stat-grid {
            grid-template-columns: repeat(2, 1fr);
            gap: 0.65rem;
        }
        .stat-item {
            padding: 0.8rem 0.9rem;
        }
        .stat-val {
            font-size: 1.3rem;
        }
        .result-card {
            padding: 1.1rem 1rem;
        }
        .th-grid {
            gap: 0.4rem;
        }
        .th-cell {
            padding: 0.48rem 0.35rem;
        }
        .th-name { font-size: 0.68rem; }
        .th-val  { font-size: 0.72rem; }
        .th-res-hi, .th-res-lo { font-size: 0.68rem; }
        .xai-row {
            grid-template-columns: 1.05fr 1fr 0.42fr;
            gap: 0.35rem;
            font-size: 0.76rem;
        }
        .stRadio [role="radiogroup"] {
            flex-wrap: wrap !important;
            gap: 0.4rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# HEADER INSTITUSI DENGAN IKON SVG PULSE
# ==============================================================================
st.markdown(
    f"""
    <div class="its-header">
        <div class="its-brand">
            <div class="its-mark">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#F6C500" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="22 12 18 12 15 20 9 4 6 12 2 12"></polyline>
                </svg>
            </div>
            <div>
                <h1>Simulasi Prediksi Risiko Stroke</h1>
                <p>Final Project Data Mining &amp; Visualisasi — Kelompok 4 &nbsp;|&nbsp; Model Final (CV PR-AUC): <strong>{meta['best_model_name']}</strong> ({meta['feature_label']}, {meta['imbalance_strategy']})</p>
            </div>
        </div>
        <div class="its-badge">Prototipe Akademik • Non-Klinis</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PRESET PROFIL CEPAT UNTUK DEMO PRESENTASI
# ==============================================================================
PRESETS = {
    "low": {
        "age": 32.0, "avg_glucose_level": 88.0, "bmi": 23.5,
        "hypertension": 0, "heart_disease": 0, "ever_married": "No",
        "work_type": "Private", "smoking_status": "never smoked",
    },
    "mid": {
        "age": 55.0, "avg_glucose_level": 110.0, "bmi": 28.0,
        "hypertension": 0, "heart_disease": 0, "ever_married": "Yes",
        "work_type": "Private", "smoking_status": "formerly smoked",
    },
    "high": {
        "age": 74.0, "avg_glucose_level": 215.0, "bmi": 31.2,
        "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
        "work_type": "Self-employed", "smoking_status": "formerly smoked",
    },
}

for k, v in PRESETS["mid"].items():
    if f"in_{k}" not in st.session_state:
        st.session_state[f"in_{k}"] = v


def apply_preset(key):
    for k, v in PRESETS[key].items():
        st.session_state[f"in_{k}"] = v


tab_pred, tab_eda, tab_model = st.tabs([
    "Simulasi Risiko",
    "Eksplorasi Data (EDA)",
    "Evaluasi Model & SHAP",
])

# ==============================================================================
# TAB 1: SIMULASI RISIKO (SPLIT-SCREEN LIVE CDSS + PER-PATIENT XAI)
# ==============================================================================
with tab_pred:
    p0, p1, p2, p3 = st.columns([1.3, 1, 1, 1.1])
    with p0:
        st.markdown(
            "<div style='padding-top:0.42rem;font-size:0.86rem;font-weight:600;color:#475569;'>Simulasi Cepat (1 Klik):</div>",
            unsafe_allow_html=True,
        )
    with p1:
        st.button("Usia Muda (32 thn)", on_click=apply_preset, args=("low",), use_container_width=True)
    with p2:
        st.button("Menengah (55 thn)", on_click=apply_preset, args=("mid",), use_container_width=True)
    with p3:
        st.button("Usia Lanjut (74 thn)", on_click=apply_preset, args=("high",), use_container_width=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.22, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            # Group 1: Demografi
            st.markdown("<div class='sec-head sec-head-first'>1. Demografi &amp; Sosial</div>", unsafe_allow_html=True)
            age = st.slider("Usia Pasien (tahun)", 1.0, 90.0, step=1.0, key="in_age")
            d1, d2 = st.columns(2, gap="medium")
            with d1:
                ever_married = st.selectbox(
                    "Status Pernikahan (Pernah Menikah)",
                    options=["Yes", "No"],
                    format_func=lambda x: "Ya" if x == "Yes" else "Belum",
                    key="in_ever_married",
                )
            with d2:
                work_type = st.selectbox(
                    "Tipe Pekerjaan",
                    options=["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                    key="in_work_type",
                )

            # Group 2: Biometrik & Riwayat Medis
            st.markdown("<div class='sec-head'>2. Biometrik &amp; Riwayat Medis</div>", unsafe_allow_html=True)
            m1, m2 = st.columns(2, gap="medium")
            with m1:
                avg_glucose_level = st.number_input(
                    "Rata-rata Glukosa Darah (mg/dL)", 50.0, 300.0, step=1.0, key="in_avg_glucose_level"
                )
                g_lbl, g_fg, g_bg = glucose_tag(avg_glucose_level)
                st.markdown(
                    f"<span style='font-size:0.78rem;color:#64748B;'>Kategori glukosa:</span>"
                    f"<span class='inline-tag' style='color:{g_fg};background:{g_bg};'>{g_lbl}</span>",
                    unsafe_allow_html=True,
                )
                hypertension = st.selectbox(
                    "Hipertensi",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="in_hypertension",
                )
            with m2:
                bmi = st.number_input(
                    "Indeks Massa Tubuh / BMI (kg/m²)", 10.0, 70.0, step=0.1, key="in_bmi"
                )
                b_lbl, b_fg, b_bg = bmi_tag(bmi)
                st.markdown(
                    f"<span style='font-size:0.78rem;color:#64748B;'>Kategori BMI:</span>"
                    f"<span class='inline-tag' style='color:{b_fg};background:{b_bg};'>{b_lbl}</span>",
                    unsafe_allow_html=True,
                )
                heart_disease = st.selectbox(
                    "Penyakit Jantung",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="in_heart_disease",
                )

            # Group 3: Gaya Hidup & Batas Keputusan
            st.markdown("<div class='sec-head'>3. Gaya Hidup &amp; Batas Keputusan</div>", unsafe_allow_html=True)
            smoking_status = st.selectbox(
                "Status Merokok",
                options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                key="in_smoking_status",
            )

            mode_th = st.radio(
                "Mode Batas Keputusan (Threshold):",
                options=[
                    f"Prioritas Recall — F2 ({meta['threshold_f2']:.3f})",
                    f"Seimbang — F1 ({meta['threshold_f1']:.3f})",
                    "Bawaan — Default (0.500)",
                ],
                horizontal=True,
            )
            if "F2" in mode_th:
                threshold = float(meta["threshold_f2"])
                active_key = "f2"
            elif "F1" in mode_th:
                threshold = float(meta["threshold_f1"])
                active_key = "f1"
            else:
                threshold = 0.50
                active_key = "def"

    # Live inference + Live per-patient TreeSHAP
    input_dict = {
        "age": age,
        "hypertension": hypertension,
        "bmi": bmi,
        "ever_married": ever_married,
        "avg_glucose_level": avg_glucose_level,
        "work_type": work_type,
        "heart_disease": heart_disease,
        "smoking_status": smoking_status,
    }
    input_df = pd.DataFrame([{k: input_dict[k] for k in meta["features"]}])
    prob = float(model.predict_proba(input_df)[0, 1])
    pred = int(prob >= threshold)
    prob_pct = prob * 100.0
    th_pct = threshold * 100.0
    shap_ranked = compute_live_shap(model, input_df)[:5]
    max_abs = max(max(abs(v) for _, v in shap_ranked), 0.15)

    # Build live diverging XAI rows HTML
    xai_rows_html = []
    for fk, sval in shap_ranked:
        lbl = FEATURE_LABELS[fk]
        w_pct = min(100.0, (abs(sval) / max_abs) * 100.0)
        if sval >= 0:
            neg_html = ""
            pos_html = f"<div class='xai-pos-bar' style='width:{w_pct:.1f}%;'></div>"
            num_col = "#991B1B"
            sign = "+"
        else:
            neg_html = f"<div class='xai-neg-bar' style='width:{w_pct:.1f}%;'></div>"
            pos_html = ""
            num_col = "#1652A8"
            sign = ""
        xai_rows_html.append(
            f"<div class='xai-row'>"
            f"<div class='xai-fname'>{lbl}</div>"
            f"<div class='xai-bar-wrap'>"
            f"<div class='xai-neg-side'>{neg_html}</div>"
            f"<div class='xai-axis'></div>"
            f"<div class='xai-pos-side'>{pos_html}</div>"
            f"</div>"
            f"<div class='xai-num' style='color:{num_col};'>{sign}{sval:.2f}</div>"
            f"</div>"
        )

    # 3-threshold comparison strip
    th_items = [
        ("f2", "Optimal F2", float(meta["threshold_f2"])),
        ("f1", "Optimal F1", float(meta["threshold_f1"])),
        ("def", "Default", 0.50),
    ]
    th_cells = []
    for k_th, name_th, val_th in th_items:
        cls_active = " th-cell-active" if k_th == active_key else ""
        is_pos = prob >= val_th
        res_cls = "th-res-hi" if is_pos else "th-res-lo"
        res_txt = "Di Atas Batas" if is_pos else "Di Bawah Batas"
        th_cells.append(
            f"<div class='th-cell{cls_active}'>"
            f"<div class='th-name'>{name_th}</div>"
            f"<div class='th-val'>{val_th*100:.1f}%</div>"
            f"<div class='{res_cls}'>{res_txt}</div>"
            f"</div>"
        )

    with col_right:
        pill_cls = "status-high" if pred == 1 else "status-low"
        pill_txt = "DI ATAS BATAS — PERLU PERHATIAN" if pred == 1 else "DI BAWAH BATAS — RISIKO RENDAH"
        gauge_svg = render_svg_gauge(prob_pct, th_pct, pred == 1)

        result_html = (
            f'<div class="result-card">'
            f'<div style="font-size:1.05rem;font-weight:700;color:#233D80;margin-bottom:0.45rem;">Hasil Simulasi Real-Time</div>'
            f'<div style="margin-bottom:0.35rem;"><span class="status-pill {pill_cls}">{pill_txt}</span></div>'
            f'{gauge_svg}'
            f'<div class="th-grid">{"".join(th_cells)}</div>'
            f'<div class="xai-title">Kontribusi Fitur pada Pasien Ini (Live TreeSHAP)</div>'
            f'<div class="xai-sub">Merah (+) mendorong skor risiko naik &nbsp;&bull;&nbsp; Biru (&minus;) menurunkan skor (log-odds model, bukan sebab-akibat).</div>'
            f'{"".join(xai_rows_html)}'
            f'<div class="disclaimer"><strong>Batasan Akademik:</strong> Simulasi edukasi berbasis <em>Stroke Prediction Dataset</em> (Kaggle), bukan alat diagnosis klinis. Skor bersifat <strong>relatif (non-kalibrasi)</strong> akibat pembobotan kelas (<em>scale_pos_weight</em>), bukan probabilitas klinis absolut. Pada batas F2 (19,5), Recall uji 0,82 namun Precision 11,05% (330 alarm keliru / ~9 alarm per 1 kasus benar).</div>'
            f'</div>'
        )
        st.markdown(result_html, unsafe_allow_html=True)

# ==============================================================================
# TAB 2: EKSPLORASI DATA (EDA)
# ==============================================================================
with tab_eda:
    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat-item">
                <div class="stat-val">5.109</div>
                <div class="stat-lbl">Data Bersih (10 prediktor)</div>
            </div>
            <div class="stat-item">
                <div class="stat-val">{summary['stroke_count']}</div>
                <div class="stat-lbl">Kasus Stroke (4,87%)</div>
            </div>
            <div class="stat-item">
                <div class="stat-val">19,5 : 1</div>
                <div class="stat-lbl">Rasio Ketimpangan Kelas</div>
            </div>
            <div class="stat-item">
                <div class="stat-val">MICE</div>
                <div class="stat-lbl">Pengisian BMI (MAE 5,4381)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eda_sub1, eda_sub2, eda_sub3 = st.tabs([
        "Distribusi & Pola Kelompok",
        "Kualitas Data & Imputasi BMI",
        "Sampel Data Bersih",
    ])

    with eda_sub1:
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            p1 = os.path.join(EDA_DIR, "01_distribusi_target.png")
            if os.path.exists(p1):
                st.image(p1, caption="Distribusi Target Stroke (Imbalance 19,5 : 1)", use_container_width=True)
        with g2:
            p7 = os.path.join(EDA_DIR, "07_heatmap_korelasi_spearman.png")
            if os.path.exists(p7):
                st.image(p7, caption="Korelasi Spearman Antar Variabel Numerik", use_container_width=True)

        p2 = os.path.join(EDA_DIR, "02_distribusi_numerik_per_stroke.png")
        if os.path.exists(p2):
            st.image(p2, caption="Distribusi & Boxplot Variabel Numerik (Median Umur: 71 vs 43 thn)", use_container_width=True)

        p4 = os.path.join(EDA_DIR, "04_stroke_per_umur_dan_bmi.png")
        if os.path.exists(p4):
            st.image(p4, caption="Persentase Stroke Menurut Kelompok Umur & Kategori BMI", use_container_width=True)

    with eda_sub2:
        p5 = os.path.join(EDA_DIR, "05_diagnostik_missing_dan_unknown.png")
        if os.path.exists(p5):
            st.image(p5, caption="Diagnostik Missing BMI (16,06% vs 3,31%; Chi-Square p = 3,16e-23) & Smoking Unknown", use_container_width=True)
        p6 = os.path.join(EDA_DIR, "06_perbandingan_imputasi_bmi.png")
        if os.path.exists(p6):
            st.image(p6, caption="Perbandingan 5 Metode Imputasi BMI (Artificial Masking 10%)", use_container_width=True)

        st.markdown("**Ringkasan Error 5 Metode Imputasi BMI (Masking 10%)**")
        imp_df = pd.DataFrame(summary["imputation_eval"]).rename(columns={"metode": "Metode"})
        for _col in ["MAE", "RMSE"]:
            if _col in imp_df.columns:
                imp_df[_col] = imp_df[_col].map(lambda v: f"{float(v):.4f}".replace(".", ","))
        st.dataframe(imp_df, use_container_width=True, hide_index=True)

    with eda_sub3:
        st.caption("50 baris pertama dari dataset bersih `stroke_clean.xlsx` (imputasi BMI konsisten menggunakan MICE / IterativeImputer).")
        st.dataframe(df_clean.head(50), use_container_width=True)

# ==============================================================================
# TAB 3: EVALUASI MODEL & SHAP
# ==============================================================================
with tab_model:
    st.markdown(
        """
        <div class="info-banner">
            <strong>Transparansi Evaluasi:</strong> <strong>XGBoost (Top-8, Cost-Sensitive)</strong> dipilih berdasarkan skor
            <strong>CV PR-AUC tertinggi (0,2083)</strong> sebelum membuka data uji. Pada held-out test set (1.022 sampel; 50 stroke),
            <strong>Random Forest</strong> mencatat Test PR-AUC tertinggi (0,2584) dan <strong>LightGBM</strong> tertinggi di ROC-AUC (0,8416),
            Precision, F1, F2, serta Balanced Accuracy. Pilihan model tidak diganti setelah melihat data uji agar evaluasi tetap objektif.
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_sub1, m_sub2, m_sub3 = st.tabs([
        "Tabel Metrik & Kurva",
        "Batas Keputusan & Confusion Matrix",
        "Seleksi Fitur, Learning Curve & SHAP",
    ])

    with m_sub1:
        st.markdown("**Perbandingan 4 Algoritma pada Held-Out Test Set (Threshold F2 OOF Masing-Masing Model)**")
        test_df = pd.DataFrame(summary["test_eval"])
        cols_show = ["Model", "Fitur", "PR_AUC", "ROC_AUC", "Th_F2", "Recall_Stroke", "Precision_Stroke", "F1_Stroke", "F2_Stroke", "Balanced_Acc"]
        disp_df = test_df[cols_show].rename(columns={
            "PR_AUC": "PR-AUC", "ROC_AUC": "ROC-AUC", "Th_F2": "Batas F2",
            "Recall_Stroke": "Recall", "Precision_Stroke": "Precision",
            "F1_Stroke": "F1", "F2_Stroke": "F2", "Balanced_Acc": "Bal. Acc",
        })
        for _col in ["PR-AUC", "ROC-AUC", "Batas F2", "Recall", "Precision", "F1", "F2", "Bal. Acc"]:
            if _col in disp_df.columns:
                disp_df[_col] = disp_df[_col].map(lambda v: f"{float(v):.4f}".replace(".", ","))
        st.dataframe(disp_df, use_container_width=True, hide_index=True)

        p_roc = os.path.join(MOD_DIR, "02_roc_pr_curves.png")
        if os.path.exists(p_roc):
            st.image(p_roc, caption="ROC Curve & Precision-Recall Curve (4 Model pada Held-Out Test Set)", use_container_width=True)

    with m_sub2:
        p_cm = os.path.join(MOD_DIR, "03_confusion_matrices.png")
        if os.path.exists(p_cm):
            st.image(p_cm, caption="Confusion Matrix XGBoost: Default 0,50 (21/50) vs Optimal F2 0,195 (41/50; 330 False Positive)", use_container_width=True)
        p_th = os.path.join(MOD_DIR, "04_threshold_tuning.png")
        if os.path.exists(p_th):
            st.image(p_th, caption="Kurva Trade-Off Recall, Precision, F1, dan F2 pada Out-of-Fold Train", use_container_width=True)

    with m_sub3:
        c_s1, c_s2 = st.columns(2, gap="medium")
        with c_s1:
            p_fs = os.path.join(MOD_DIR, "01_feature_selection_ranking.png")
            if os.path.exists(p_fs):
                st.image(p_fs, caption="Konsensus Feature Selection (MI + RFE + Lasso L1)", use_container_width=True)
            p_lc = os.path.join(MOD_DIR, "05_learning_curve.png")
            if os.path.exists(p_lc):
                st.image(p_lc, caption="Learning Curve XGBoost (PR-AUC)", use_container_width=True)
        with c_s2:
            p_shap = os.path.join(MOD_DIR, "06_shap_summary.png")
            if os.path.exists(p_shap):
                st.image(p_shap, caption="SHAP Summary Plot XGBoost (Kontribusi Fitur — Bukan Bukti Kausal)", use_container_width=True)
