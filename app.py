import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Simulasi Risiko Stroke — FP DMV Kelompok 5 ITS",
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
# DESIGN SYSTEM — OFFICIAL ITS ACADEMIC LIGHT THEME (WORK SANS + TABULAR NUMS)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Work+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Work Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1E293B;
    }

    .stApp {
        background-color: #F8FAFC;
    }

    /* Hide default Streamlit deploy chrome & tighten top spacing */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }

    /* Custom selection & scrollbar */
    ::selection {
        background: #DCE7FA;
        color: #233D80;
    }

    /* Top Header Bar */
    .its-header {
        background: #233D80;
        color: #FFFFFF;
        padding: 1.35rem 1.85rem;
        border-radius: 10px;
        margin-bottom: 1.4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .its-header h1 {
        color: #FFFFFF !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .its-header p {
        color: #CBD9F4;
        font-size: 0.92rem;
        margin: 0.35rem 0 0 0;
    }
    .its-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F6C500;
        padding: 0.45rem 0.9rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.75rem;
        border-bottom: 1px solid #CBD5E1;
        background-color: transparent;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 0.25rem;
        background-color: transparent;
        font-size: 0.98rem;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        color: #233D80 !important;
        border-bottom-color: #233D80 !important;
    }

    /* Clean bordered panels (full border, subtle shadow, no one-sided stripes) */
    .panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .panel-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #233D80;
        margin: 0 0 0.25rem 0;
    }
    .panel-sub {
        font-size: 0.86rem;
        color: #475569;
        margin: 0 0 1rem 0;
    }

    /* Result readout */
    .result-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.5rem 1.6rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .prob-number {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 3rem;
        font-weight: 600;
        line-height: 1.05;
        letter-spacing: -0.03em;
        margin: 0.2rem 0 0.4rem 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.9rem;
    }
    .status-high {
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .status-low {
        background: #ECFDF5;
        color: #166534;
        border: 1px solid #A7F3D0;
    }

    /* Scale bar with threshold marker */
    .scale-wrap {
        position: relative;
        margin: 1.4rem 0 0.8rem 0;
    }
    .scale-track {
        height: 12px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        position: relative;
    }
    .scale-fill-high {
        height: 100%;
        background: #B91C1C;
        border-radius: 999px;
        transition: width 0.25s ease-out;
    }
    .scale-fill-low {
        height: 100%;
        background: #233D80;
        border-radius: 999px;
        transition: width 0.25s ease-out;
    }
    .scale-marker {
        position: absolute;
        top: -6px;
        width: 3px;
        height: 24px;
        background: #D97706;
        border-radius: 2px;
    }
    .scale-labels {
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.45rem;
    }

    /* Compact stat row */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.9rem;
        margin: 0.8rem 0 1.4rem 0;
    }
    .stat-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.15rem;
    }
    .stat-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.55rem;
        font-weight: 600;
        color: #233D80;
        line-height: 1.15;
    }
    .stat-lbl {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.25rem;
    }

    /* Disclaimer notice */
    .disclaimer {
        background: #FEF9E7;
        border: 1px solid #F3D97E;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        font-size: 0.86rem;
        color: #714500;
        line-height: 1.45;
        margin-top: 1rem;
    }

    /* Tabular numbers in dataframes */
    .stDataFrame {
        font-variant-numeric: tabular-nums;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# HEADER INSTITUSI
# ==============================================================================
st.markdown(
    f"""
    <div class="its-header">
        <div>
            <h1>Simulasi Prediksi Risiko Stroke</h1>
            <p>Final Project Data Mining &amp; Visualisasi — Kelompok 5 &nbsp;|&nbsp; Model Terpilih (CV PR-AUC): <strong>{meta['best_model_name']}</strong> ({meta['feature_label']}, {meta['imbalance_strategy']})</p>
        </div>
        <div class="its-badge">Prototipe Akademik • Non-Klinis</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PRESET STATE UNTUK DEMO CEPAT SAAT PRESENTASI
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
# TAB 1: SIMULASI RISIKO (2-KOLOM OPERATE MODE — LIVE RESULT)
# ==============================================================================
with tab_pred:
    # Quick preset buttons for seamless live presentation demo
    pcol0, pcol1, pcol2, pcol3 = st.columns([1.4, 1, 1, 1.2])
    with pcol0:
        st.markdown(
            "<div style='padding-top:0.4rem;font-size:0.88rem;font-weight:600;color:#475569;'>Contoh Profil Cepat:</div>",
            unsafe_allow_html=True,
        )
    with pcol1:
        st.button("Usia Muda (32 thn)", on_click=apply_preset, args=("low",), use_container_width=True)
    with pcol2:
        st.button("Menengah (55 thn)", on_click=apply_preset, args=("mid",), use_container_width=True)
    with pcol3:
        st.button("Usia Lanjut (74 thn)", on_click=apply_preset, args=("high",), use_container_width=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.32, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-title'>Profil 8 Fitur Utama (Top-8)</div>"
                "<div class='panel-sub'>Ubah nilai di bawah ini — estimasi probabilitas di sisi kanan otomatis diperbarui.</div>",
                unsafe_allow_html=True,
            )

            c_a, c_b = st.columns(2, gap="medium")
            with c_a:
                age = st.slider("Usia (tahun)", 1.0, 90.0, step=1.0, key="in_age")
                avg_glucose_level = st.number_input(
                    "Rata-rata Glukosa Darah (mg/dL)", 50.0, 300.0, step=1.0, key="in_avg_glucose_level"
                )
                bmi = st.number_input(
                    "Indeks Massa Tubuh / BMI (kg/m²)", 10.0, 70.0, step=0.1, key="in_bmi"
                )
                hypertension = st.selectbox(
                    "Riwayat Hipertensi",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="in_hypertension",
                )

            with c_b:
                heart_disease = st.selectbox(
                    "Riwayat Penyakit Jantung",
                    options=[0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="in_heart_disease",
                )
                ever_married = st.selectbox(
                    "Status Pernikahan (Pernah Menikah)",
                    options=["Yes", "No"],
                    format_func=lambda x: "Ya" if x == "Yes" else "Belum",
                    key="in_ever_married",
                )
                work_type = st.selectbox(
                    "Tipe Pekerjaan",
                    options=["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                    key="in_work_type",
                )
                smoking_status = st.selectbox(
                    "Status Merokok",
                    options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                    key="in_smoking_status",
                )

            st.markdown("<hr style='margin:0.9rem 0;border:none;border-top:1px solid #E2E8F0;'>", unsafe_allow_html=True)

            mode_th = st.radio(
                "Batas Keputusan (Threshold):",
                options=[
                    f"Prioritas Recall — Optimal F2 ({meta['threshold_f2']:.3f})",
                    f"Seimbang — Optimal F1 ({meta['threshold_f1']:.3f})",
                    "Bawaan — Default (0.500)",
                ],
                horizontal=True,
            )
            if "Optimal F2" in mode_th:
                threshold = float(meta["threshold_f2"])
                th_desc = "Memaksimalkan F2 di data latih (Recall uji 0,82; Precision 0,1105)."
            elif "Optimal F1" in mode_th:
                threshold = float(meta["threshold_f1"])
                th_desc = "Menyeimbangkan Precision dan Recall (F1 out-of-fold)."
            else:
                threshold = 0.50
                th_desc = "Batas standar 50% (Recall uji hanya 0,42 — banyak stroke terlewat)."
            st.caption(th_desc)

    # Live model inference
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

    with col_right:
        pill_cls = "status-high" if pred == 1 else "status-low"
        pill_txt = "DI ATAS BATAS — PERLU PERHATIAN" if pred == 1 else "DI BAWAH BATAS — RISIKO RENDAH"
        num_color = "#991B1B" if pred == 1 else "#233D80"
        fill_cls = "scale-fill-high" if pred == 1 else "scale-fill-low"
        bar_w = min(max(prob_pct, 1.5), 100.0)
        th_pos = min(max(th_pct, 2.0), 98.0)

        interp = (
            f"Estimasi probabilitas (<strong>{prob_pct:.2f}%</strong>) melampaui batas keputusan aktif "
            f"(<strong>{th_pct:.1f}%</strong>). Pada mode skrining awal, hasil ini menandai perlunya evaluasi medis lebih lanjut."
            if pred == 1
            else f"Estimasi probabilitas (<strong>{prob_pct:.2f}%</strong>) berada di bawah batas keputusan aktif "
            f"(<strong>{th_pct:.1f}%</strong>). Tetap jaga pemantauan rutin tekanan darah, gula darah, dan gaya hidup."
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="panel-title">Hasil Simulasi Model</div>
                <div class="panel-sub">Keluaran probabilitas XGBoost (Top-8, Cost-Sensitive)</div>
                <div class="status-pill {pill_cls}">{pill_txt}</div>
                <div style="font-size:0.82rem;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">Estimasi Probabilitas Risiko</div>
                <div class="prob-number" style="color:{num_color};">{prob_pct:.2f}%</div>
                <div class="scale-wrap">
                    <div class="scale-track">
                        <div class="{fill_cls}" style="width:{bar_w:.1f}%;"></div>
                    </div>
                    <div class="scale-marker" style="left:calc({th_pos:.1f}% - 1.5px);" title="Batas Keputusan {th_pct:.1f}%"></div>
                    <div class="scale-labels">
                        <span>0%</span>
                        <span style="color:#B45309;font-weight:600;">Batas aktif: {th_pct:.1f}%</span>
                        <span>100%</span>
                    </div>
                </div>
                <p style="font-size:0.9rem;color:#334155;line-height:1.55;margin:1rem 0 0 0;">{interp}</p>
                <div class="disclaimer">
                    <strong>Batasan Akademik:</strong> Aplikasi ini adalah prototipe edukasi berbasis dataset publik Kaggle (<em>Stroke Prediction Dataset</em>), bukan alat diagnosis klinis. Pada batas F2 (0,195), Precision uji tercatat 11,05% (330 alarm keliru).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
        st.dataframe(pd.DataFrame(summary["imputation_eval"]), use_container_width=True, hide_index=True)

    with eda_sub3:
        st.caption("50 baris pertama dari dataset bersih `stroke_clean.xlsx` (imputasi BMI konsisten menggunakan MICE / IterativeImputer).")
        st.dataframe(df_clean.head(50), use_container_width=True)

# ==============================================================================
# TAB 3: EVALUASI MODEL & SHAP
# ==============================================================================
with tab_model:
    st.markdown(
        """
        <div class="disclaimer" style="margin-top:0;margin-bottom:1.1rem;background:#F3F6FC;border-color:#CBD5E1;color:#1E293B;">
            <strong>Catatan Transparansi Evaluasi:</strong> <strong>XGBoost (Top-8, Cost-Sensitive)</strong> dipilih berdasarkan skor
            <strong>CV PR-AUC tertinggi (0,2083)</strong> sebelum membuka data uji. Pada held-out test set (1.022 sampel; 50 stroke),
            <strong>Random Forest</strong> mencatat Test PR-AUC tertinggi (0,2584) dan <strong>LightGBM</strong> tertinggi di ROC-AUC (0,8416),
            Precision, F1, F2, serta Balanced Accuracy. Pilihan model tidak diubah setelah melihat data uji agar evaluasi tetap objektif.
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
