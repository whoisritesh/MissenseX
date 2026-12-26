# Explainable Hybrid Deep Learning Framework for Human Missense Variant Pathogenicity Prediction Using Long-Range Protein Language Model Embeddings and Biochemical Features

## Abstract
Accurate interpretation of human missense single-nucleotide variants (SNVs) remains a central bottleneck in clinical genomics, where Variants of Uncertain Significance (VUS) outnumber classified alleles. Existing computational predictors often suffer from gene-level memorization (Type 2 circularity), reliance on overlapping meta-predictor ensembles, and limited interpretability. Here, we present a leak-free, explainable hybrid deep learning framework combining long-range protein language model representations from **ESM-2 3B (`facebook/esm2_t36_3B_UR50D`)** with 36 explicit physicochemical and nucleotide-level substitution features. On a curated **ClinVar GRCh38** cohort of **63,049 verified missense SNVs** mapped to reviewed **UniProt Swiss-Prot** sequences, our regularized hybrid network achieved a **5-fold gene-held-out ROC-AUC of 0.9545 ± 0.0053**, **PR-AUC of 0.9346 ± 0.0075**, **MCC of 0.7713 ± 0.0159**, and **Brier score of 0.0845 ± 0.0057**—outperforming context-free biochemical baselines (XGBoost: ROC-AUC 0.7603), local 1D CNNs (0.8494), and 41-aa ESM-2 3B hybrid models (0.9088 ± 0.0129). Crucially, on mixed genes containing both pathogenic and benign variants, the model achieved **0.9544 ROC-AUC (0.9636 PR-AUC)**, and on a prospective **2026 ClinVar temporal holdout (n = 25,958)** it retained **0.9562 ROC-AUC (0.8967 PR-AUC)**.

## 1. Introduction & Research Gaps
Missense SNVs alter a single amino acid and produce effects ranging from benign polymorphisms to loss-of-function or dominant-negative mechanisms. Standard evaluation protocols frequently overstate performance by allowing homologous or identical genes to appear across training and test splits. This study addresses three core gaps:
1. **Gene-level memorization vs. variant-level discrimination:** Enforcing zero-overlap gene-held-out 5-fold cross-validation (`GroupKFold`) and reporting **mixed-gene** discrimination metrics.
2. **Long-range protein context vs. local sequence windows:** Quantifying the performance gain of expanding pretrained protein language model context from 41 aa to 512 aa without meta-predictor or allele-frequency leakage.
3. **Interpretability and calibration:** Pairing modality-level ablation and Gradient × Input feature attribution with Brier score calibration across prospective 2026 submissions.

## 2. Methods

### 2.1 Dataset Curation & Preprocessing
- **ClinVar (GRCh38):** Filtered from 9,370,836 raw records (`variant_summary.txt.gz`) to GRCh38, canonical chromosomes (1–22, X, Y), SNVs, high-confidence review status (≥2 gold stars; no conflicts), and binary labels (`Pathogenic/Likely pathogenic` = 1, `Benign/Likely benign` = 0), yielding **410,828 SNVs**.
- **Missense Extraction:** Validated single-base `A/C/G/T` alleles, deduplicated on `(Chr, Start, Ref, Alt)`, and parsed HGVS missense annotations to obtain **67,819 missense SNVs** across **7,509 unique genes** (41,689 Benign/LB; 26,130 Pathogenic/LP; 1,955 mixed genes).
- **UniProt Mapping:** Mapped to 20,211 reviewed human Swiss-Prot sequences (99.5% gene symbol match) and verified exact `RefAA` coordinate agreement, yielding **63,049 verified variants** (93.4% exact match).

### 2.2 Feature Engineering & Representation
- **Biochemical & DNA Features (36 features):** Kyte-Doolittle hydrophobicity, molecular weight, net charge at pH 7.4, Grantham volume/polarity/composition and distance, Pro/Gly/Cys disruption flags, transition/transversion (`Ti/Tv`), and GC change.
- **Pretrained Protein Language Model (`ESM-2 3B`):** Extracted last-hidden-state (`2,560`-d) mutation-site embeddings from `facebook/esm2_t36_3B_UR50D` (`bfloat16`) for both wild-type (WT) and mutant (MT) sequences, storing `[wt_emb, mt_emb - wt_emb]` (`5,120`-d) for **41-aa** and **512-aa** windows centered on the mutation.

### 2.3 Model Architecture & Validation
- **Baselines:** Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost on 36 biochemical features.
- **Deep Learning:** 1D `ProteinContextCNN` on one-hot encoded 41-aa WT/MT/diff windows; `ESM2MLP` on `5,120`-d embeddings; and `RegularizedHybridNet` fusing `ESM-2 3B` embeddings (`5120 → 256` with LayerNorm, GELU, Dropout 0.3/0.5) and biochemical features (`36 → 64`) into a fused head (`320 → 128 → 1`), trained with `BCEWithLogitsLoss(pos_weight)`, `AdamW(lr=3e-4, weight_decay=1e-2)`, and cosine annealing.
- **Validation:** 5-fold gene-held-out `GroupKFold` (`0` gene overlap) plus a prospective temporal split (train `EvalYear ≤ 2025`, n = 37,060; test `EvalYear == 2026`, n = 25,958). No meta-predictor scores (CADD, REVEL, AlphaMissense) or population allele frequencies (gnomAD) were used.

## 3. Results

| Model | Window | Split | ROC-AUC | PR-AUC | MCC | Brier | Mixed-Gene ROC-AUC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost (36 BioChem) | — | Gene-Held-Out | 0.7603 | 0.6840 | 0.3781 | 0.2008 | 0.7728 |
| ProteinContextCNN | 41 aa | Gene-Held-Out | 0.8494 | 0.7871 | 0.5059 | 0.1713 | 0.8484 |
| ESM-2 3B MLP | 41 aa | Gene-Held-Out | 0.9037 | 0.8735 | 0.6195 | 0.1346 | 0.9094 |
| Hybrid ESM-2 3B + BioChem | 41 aa | Gene-Held-Out | 0.9072 | 0.8765 | 0.6349 | 0.1197 | 0.9114 |
| Regularized Hybrid | 41 aa | 5-Fold GroupKFold | 0.9088 ± 0.0129 | 0.8786 ± 0.0165 | 0.6443 ± 0.0285 | 0.1218 ± 0.0105 | 0.9109 ± 0.0142 |
| **Regularized Hybrid** | **512 aa** | **5-Fold GroupKFold** | **0.9545 ± 0.0053** | **0.9346 ± 0.0075** | **0.7713 ± 0.0159** | **0.0845 ± 0.0057** | **0.9544 ± 0.0066** |
| **Regularized Hybrid** | **512 aa** | **Temporal 2026** | **0.9562** | **0.8967** | **0.7386** | **0.0857** | **0.9542** |

## 4. Limitations & Future Work
- **Scope:** Restricted to missense SNVs mapped to reviewed Swiss-Prot canonical sequences; synonymous, splice-site, and indel variants remain future extensions.
- **Unmodeled modalities:** Population allele frequencies (`gnomAD v4`, Track B), DNA-level local context (`DNABERT-2` / `SpliceAI`), and explicit 3D structural coordinates (AlphaFold2 pLDDT / disordered regions) were excluded from Track A to maintain a clean de novo sequence benchmark.
- **Clinical disclaimer:** All outputs are computational research aids and are not intended for clinical diagnosis.
