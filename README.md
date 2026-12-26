# Explainable Hybrid Deep Learning for Missense Variant Pathogenicity

A leak-free, explainable deep learning pipeline for predicting human missense single-nucleotide variant (SNV) pathogenicity by fusing **long-range `ESM-2 3B` protein language model embeddings (512-aa window)** with **36 explicit biochemical and nucleotide-level features**.

> **Disclaimer:** Research aid only. All predictions are computational estimates and are **not** intended for clinical diagnosis.

---

## Highlights
- **Pure Track A (zero leakage):** Excludes meta-predictor ensembles (`CADD`, `REVEL`, `AlphaMissense`) and population allele frequencies (`gnomAD`).
- **Zero-overlap validation:** Evaluated using 5-fold **gene-held-out `GroupKFold`** CV and a **prospective 2026 ClinVar temporal holdout**.
- **Long-range context gain:** Expanding ESM-2 3B from **41 aa → 512 aa** improved 5-fold ROC-AUC from **`0.9088 ± 0.0129`** to **`0.9545 ± 0.0053`** (**+0.0457**).
- **Explainable AI (XAI):** Includes modality ablation and local **Grad × Input** biochemical attributions.
- **Automated HTML reports & CLI:** Every prediction generates a self-contained dark-glassmorphic HTML report inside `results/reports/`.

---

## Benchmark Results

| Model | Window | Split | ROC-AUC | PR-AUC | MCC | Brier | Mixed-Gene ROC-AUC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost (36 BioChem) | — | Gene-Held-Out | 0.7603 | 0.6840 | 0.3781 | 0.2008 | 0.7728 |
| `ProteinContextCNN` | 41 aa | Gene-Held-Out | 0.8494 | 0.7871 | 0.5059 | 0.1713 | 0.8484 |
| `ESM-2 3B` MLP | 41 aa | Gene-Held-Out | 0.9037 | 0.8735 | 0.6195 | 0.1346 | 0.9094 |
| Regularized Hybrid (5-Fold) | 41 aa | GroupKFold | 0.9088 ± 0.0129 | 0.8786 ± 0.0165 | 0.6443 ± 0.0285 | 0.1218 ± 0.0105 | 0.9109 ± 0.0142 |
| **Regularized Hybrid (5-Fold)** | **512 aa** | **GroupKFold** | **0.9545 ± 0.0053** | **0.9346 ± 0.0075** | **0.7713 ± 0.0159** | **0.0845 ± 0.0057** | **0.9544 ± 0.0066** |
| **Regularized Hybrid** | **512 aa** | **Temporal 2026** | **0.9562** | **0.8967** | **0.7386** | **0.0857** | **0.9542** |

---

## Example CLI Predictions (`predict_variant.py`)

| Variant | Context | Predicted Probability | Assessment | Grantham |
| :--- | :--- | :---: | :--- | :---: |
| `TP53 : p.R248W` | DNA-binding hotspot | **99.07%** | High Pathogenicity Risk | 101.3 |
| `BRCA1 : p.C61G` | RING-domain cysteine | **99.17%** | High Pathogenicity Risk | 158.2 |
| `BRCA1 : p.C181G` | Outside RING site | **3.65%** | Low Risk / Likely Benign | 158.2 |

---

## Quick Start

### 1. Predict Any Human Missense Variant (CLI + HTML Report)
```bash
# With arguments
python src/evaluation/predict_variant.py --gene TP53 --pos 248 --ref R --alt W --ref-nt C --alt-nt T

# Or interactive prompt mode
python src/evaluation/predict_variant.py   

Launch the Streamlit Dashboard

streamlit run app/streamlit_app.py


Repo Structure



MissenseX/
├── app/
│   └── streamlit_app.py                     # Interactive dark-glassmorphic Streamlit dashboard
│
├── data/
│   └── processed/
│       ├── clinvar_grch38_missense_clean.tsv
│       ├── clinvar_grch38_snv_clean.tsv
│       └── clinvar_grch38_snv_highconf.tsv  # (Raw FASTA, .parquet & .npy caches are gitignored)
│
├── reports/
│   └── manuscript_draft.md                  # Full scientific manuscript draft (Abstract–Limitations)
│
├── results/
│   ├── phase5_baseline_metrics.csv          # Classical ML baselines (36 biochemical/DNA features)
│   ├── phase6_cnn_metrics.csv               # 1D ProteinContextCNN (41-aa window) metrics
│   ├── phase6_7_esm2_hybrid_metrics.csv     # 41-aa ESM-2 3B MLP & hybrid comparison
│   ├── phase8_5fold_groupkfold.csv          # 5-fold gene-held-out CV (41-aa)
│   ├── phase8_temporal_2026.csv             # 2026 temporal holdout (41-aa)
│   ├── phase8_512_5fold_groupkfold.csv      # 5-fold gene-held-out CV (512-aa flagship)
│   ├── phase8_512_temporal_2026.csv         # 2026 temporal holdout (512-aa flagship)
│   ├── phase9_modality_ablation.csv         # Modality ablation (41-aa)
│   ├── phase9_biochem_attribution.csv       # Grad × Input feature attributions (41-aa)
│   ├── phase9_512_modality_ablation.csv     # Modality ablation (512-aa)
│   ├── phase9_512_biochem_attribution.csv   # Grad × Input feature attributions (512-aa)
│   └── reports/                             # Auto-generated, self-contained HTML reports
│       ├── index.html                       # Master gallery linking all held-out test reports
│       ├── ALPL_p.A40V.html                 # Known Pathogenic / LP (Fold 1 held-out)
│       ├── CHM_p.Q63H.html                  # Known Pathogenic / LP (Fold 1 held-out)
│       ├── GALT_p.E271D.html                # Known Pathogenic / LP (Fold 1 held-out)
│       ├── OTC_p.P169L.html                 # Known Pathogenic / LP (Fold 1 held-out)
│       ├── CHM_p.D3G.html                   # Known Benign / LB (Fold 1 held-out)
│       ├── DMXL2_p.D1992E.html              # Known Benign / LB (Fold 1 held-out)
│       ├── DVL1_p.R151W.html                # Known Benign / LB (Fold 1 held-out)
│       ├── IL23R_p.V362I.html               # Known Benign / LB (Fold 1 held-out)
│       ├── UNKNOWN_ACSF3_p.R558W.html       # Blinded / exploratory test (Fold 1 held-out)
│       ├── UNKNOWN_RYR1_p.H3981Y.html       # Blinded / exploratory test (Fold 1 held-out)
│       ├── UNKNOWN_SETD2_p.R402Q.html       # Blinded / exploratory test (Fold 1 held-out)
│       ├── UNKNOWN_TUBB3_p.V255I.html       # Blinded / exploratory test (Fold 1 held-out)
│       ├── CLI_BRCA1_p.C61G.html            # On-demand CLI example (99.17%, High Risk)
│       ├── CLI_BRCA1_p.C181G.html           # On-demand CLI example (3.65%, Low Risk)
│       └── CLI_TP53_p.R248W.html            # On-demand CLI example (99.07%, High Risk)
│
├── src/
│   ├── data/
│   │   └── filter_clinvar.py                # Filter raw ClinVar GRCh38 records (≥2 stars)
│   ├── preprocessing/
│   │   └── clean_and_extract_missense.py    # Deduplicate SNVs & parse HGVS missense annotations
│   ├── features/
│   │   ├── map_uniprot_sequences.py         # Map variants to reviewed human Swiss-Prot sequences
│   │   ├── build_physicochemical_features.py# Engineer 36 biochemical & DNA substitution features
│   │   ├── extract_esm2_3b.py               # Extract 41-aa WT/Delta ESM-2 3B embeddings
│   │   └── extract_esm2_3b_512.py           # Extract 512-aa WT/Delta ESM-2 3B embeddings
│   ├── models/
│   │   ├── train_baselines.py               # Train classical ML baselines (LogReg, RF, HGB, XGB)
│   │   ├── train_cnn.py                     # Train 1D ProteinContextCNN (41-aa)
│   │   └── train_esm2_and_hybrid.py         # Train ESM-2 MLP & Hybrid networks
│   ├── evaluation/
│   │   ├── phase8_cv_and_temporal.py        # 5-fold GroupKFold + 2026 temporal (41-aa)
│   │   ├── phase8_512_cv_and_temporal.py    # 5-fold GroupKFold + 2026 temporal (512-aa)
│   │   ├── phase9_xai_analysis.py           # Modality ablation & Grad × Input (41-aa)
│   │   ├── phase9_512_xai_analysis.py       # Modality ablation & Grad × Input (512-aa)
│   │   ├── test_examples_html_report.py     # Generate 12 held-out benchmark HTML reports
│   │   └── predict_variant.py               # On-demand CLI predictor for any human variant
│   └── visualization/
│       └── html_reporter.py                 # Reusable HTML report & index generator module
│
├── .gitignore                               # Excludes .venv, raw data, .npy, .parquet, .pt, .zip
└── PROJECT_DOCUMENTATION.txt                # Complete end-to-end project notes, commands & outputs
