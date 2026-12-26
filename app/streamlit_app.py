import os
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Variant Pathogenicity Framework",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
    .stApp { background-color: #050507; color: #f4f4f5; }
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(24, 24, 27, 0.72);
        border: 1px solid rgba(113, 113, 122, 0.35);
        backdrop-filter: blur(12px);
        padding: 1rem 1.2rem;
        border-radius: 0.75rem;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: #a1a1aa !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f4f4f5 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🧬 Explainable Hybrid Deep Learning for Missense Variant Pathogenicity")
st.caption(
    "Research Aid Only — Predictions are derived from computational models (ESM-2 3B 512-aa + Biochemical/DNA features) "
    "with zero meta-predictor leakage and are NOT intended for clinical diagnosis."
)

# --- Key Results Summary Row (512-aa Flagship Model) ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("5-Fold Gene-Held-Out ROC-AUC", "0.9545 ± 0.0053", "+0.0457 vs 41-aa")
c2.metric("Mixed-Gene PR-AUC", "0.9636 ± 0.0043", "+0.0326 vs 41-aa")
c3.metric("5-Fold MCC", "0.7713 ± 0.0159", "+0.1270 vs 41-aa")
c4.metric("Temporal 2026 ROC-AUC", "0.9562", "+0.0524 vs 41-aa")

tab1, tab2, tab3 = st.tabs(["📊 Model Progression", "🔍 Explainable AI (XAI)", "🧪 Substitution Inspector"])

with tab1:
    st.subheader("Progressive Benchmark (Zero-Overlap Gene-Held-Out Evaluation)")
    summary_data = pd.DataFrame([
        {"Model": "Phase 5: XGBoost (36 BioChem)", "Window": "N/A", "ROC_AUC": 0.7603, "PR_AUC": 0.6840, "MCC": 0.3781, "Brier": 0.2008},
        {"Model": "Phase 6: ProteinContextCNN", "Window": "41 aa", "ROC_AUC": 0.8494, "PR_AUC": 0.7871, "MCC": 0.5059, "Brier": 0.1713},
        {"Model": "Phase 6: ESM-2 3B MLP (5,120-d)", "Window": "41 aa", "ROC_AUC": 0.9037, "PR_AUC": 0.8735, "MCC": 0.6195, "Brier": 0.1346},
        {"Model": "Phase 7: Hybrid ESM-2 3B + BioChem", "Window": "41 aa", "ROC_AUC": 0.9072, "PR_AUC": 0.8765, "MCC": 0.6349, "Brier": 0.1197},
        {"Model": "Phase 8: Regularized Hybrid (5-Fold Mean)", "Window": "41 aa", "ROC_AUC": 0.9088, "PR_AUC": 0.8786, "MCC": 0.6443, "Brier": 0.1218},
        {"Model": "Phase 8: Regularized Hybrid (5-Fold Mean)", "Window": "512 aa", "ROC_AUC": 0.9545, "PR_AUC": 0.9346, "MCC": 0.7713, "Brier": 0.0845},
        {"Model": "Phase 8: Temporal 2026 Holdout (n=25,958)", "Window": "512 aa", "ROC_AUC": 0.9562, "PR_AUC": 0.8967, "MCC": 0.7386, "Brier": 0.0857},
    ])
    st.dataframe(summary_data, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 5-Fold Gene-Held-Out CV (512-aa)")
        path_cv = "results/phase8_512_5fold_groupkfold.csv"
        if os.path.exists(path_cv):
            st.dataframe(pd.read_csv(path_cv), use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("#### Prospective Temporal Holdout (2026, 512-aa)")
        path_t = "results/phase8_512_temporal_2026.csv"
        if os.path.exists(path_t):
            st.dataframe(pd.read_csv(path_t), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Modality Ablation (Fold 1 Held-Out Genes)")
    ab_512 = "results/phase9_512_modality_ablation.csv"
    ab_41 = "results/phase9_modality_ablation.csv"
    ab_path = ab_512 if os.path.exists(ab_512) else ab_41
    if os.path.exists(ab_path):
        st.caption(f"Showing: `{ab_path}`")
        ab_df = pd.read_csv(ab_path)
        st.dataframe(ab_df, use_container_width=True, hide_index=True)
        st.bar_chart(ab_df.set_index("Condition")["ROC_AUC"])

    st.subheader("Biochemical Feature Attribution (Mean |Grad × Input|)")
    at_512 = "results/phase9_512_biochem_attribution.csv"
    at_41 = "results/phase9_biochem_attribution.csv"
    at_path = at_512 if os.path.exists(at_512) else at_41
    if os.path.exists(at_path):
        st.caption(f"Showing: `{at_path}`")
        at_df = pd.read_csv(at_path).head(12)
        st.bar_chart(at_df.set_index("Feature")["Mean_Abs_Attribution"])
        st.dataframe(at_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Biochemical Substitution Calculator")
    st.write("Explore the explicit physicochemical properties fed into the hybrid network for any missense substitution.")
    HYDRO = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,"H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,"T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}
    CHARGE = {"A":0,"R":1,"N":0,"D":-1,"C":0,"Q":0,"E":-1,"G":0,"H":0.1,"I":0,"L":0,"K":1,"M":0,"F":0,"P":0,"S":0,"T":0,"W":0,"Y":0,"V":0}
    VOL = {"A":31,"R":124,"N":56,"D":54,"C":55,"Q":85,"E":83,"G":3,"H":96,"I":111,"L":111,"K":119,"M":105,"F":132,"P":32.5,"S":32,"T":61,"W":170,"Y":136,"V":84}
    POL = {"A":8.1,"R":10.5,"N":11.6,"D":13.0,"C":5.5,"Q":10.5,"E":12.3,"G":9.0,"H":10.4,"I":5.2,"L":4.9,"K":11.3,"M":5.7,"F":5.2,"P":8.0,"S":9.2,"T":8.6,"W":5.4,"Y":6.2,"V":5.9}
    COMP = {"A":0.0,"R":0.65,"N":1.33,"D":1.38,"C":2.75,"Q":0.89,"E":0.92,"G":0.74,"H":0.58,"I":0.0,"L":0.0,"K":0.33,"M":0.0,"F":0.0,"P":0.39,"S":1.42,"T":0.71,"W":0.13,"Y":0.20,"V":0.0}
    aas = list(HYDRO.keys())

    c1, c2 = st.columns(2)
    ref_aa = c1.selectbox("Reference Amino Acid", aas, index=aas.index("R"))
    alt_aa = c2.selectbox("Alternate Amino Acid", aas, index=aas.index("W"))

    dc, dp, dv = COMP[alt_aa] - COMP[ref_aa], POL[alt_aa] - POL[ref_aa], VOL[alt_aa] - VOL[ref_aa]
    grantham = 50.723 * np.sqrt(1.833 * dc**2 + 0.1018 * dp**2 + 0.000399 * dv**2)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Grantham Distance", f"{grantham:.1f}")
    m2.metric("Δ Hydrophobicity", f"{HYDRO[alt_aa] - HYDRO[ref_aa]:+.1f}")
    m3.metric("Δ Volume", f"{dv:+.1f}")
    m4.metric("Δ Charge", f"{CHARGE[alt_aa] - CHARGE[ref_aa]:+.1f}")
