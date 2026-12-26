import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    f1_score, brier_score_loss, accuracy_score
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

INPUT_PATH = "data/processed/missense_features_physicochem.parquet"
RESULTS_PATH = "results/phase5_baseline_metrics.csv"

SEED = 42

def get_feature_cols(df):
    return [c for c in df.columns if any(c.startswith(p) for p in [
        "hydro_", "mw_", "charge_", "vol_", "pol_", "comp_", "grantham",
        "to_", "from_", "is_transition", "ref_is_gc", "alt_is_gc", "delta_gc"
    ])]

def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
    }

def build_models(pos_weight):
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.05,
            class_weight="balanced", random_state=SEED
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=pos_weight, eval_metric="logloss",
            n_jobs=-1, random_state=SEED, verbosity=0
        )
    return models

def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_parquet(INPUT_PATH)
    feature_cols = get_feature_cols(df)
    print(f"Loaded {len(df):,} variants with {len(feature_cols)} features. XGBoost available: {HAS_XGB}")

    X = df[feature_cols].values
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    # Compute imbalance ratio for XGBoost scale_pos_weight
    pos_weight = (y == 0).sum() / (y == 1).sum()

    # Define the two splits
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    rand_train_idx, rand_test_idx = next(sss.split(X, y))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    gene_train_idx, gene_test_idx = next(gss.split(X, y, groups=groups))

    # Verify zero gene overlap in gene-held-out split
    train_genes = set(groups[gene_train_idx])
    test_genes = set(groups[gene_test_idx])
    overlap = len(train_genes & test_genes)
    print(f"Gene-held-out split check -> train genes: {len(train_genes):,}, test genes: {len(test_genes):,}, overlap: {overlap}")

    splits = [
        ("Random_80_20", rand_train_idx, rand_test_idx),
        ("GeneHeldOut_80_20", gene_train_idx, gene_test_idx),
    ]

    rows = []
    for split_name, tr_idx, te_idx in splits:
        print(f"\n=== Running Split: {split_name} ===")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Identify mixed-gene subset inside the test set (both P/LP and B/LB in same gene)
        te_df = df.iloc[te_idx]
        mixed_set = set(te_df.groupby("GeneSymbol")["Label"].nunique().loc[lambda s: s == 2].index)
        mixed_mask = te_df["GeneSymbol"].isin(mixed_set).values

        models = build_models(pos_weight)
        for model_name, model in models.items():
            model.fit(X_tr, y_tr)
            y_prob = model.predict_proba(X_te)[:, 1]
            metrics = evaluate_predictions(y_te, y_prob)
            metrics_mixed = evaluate_predictions(y_te[mixed_mask], y_prob[mixed_mask])

            row = {
                "Split": split_name,
                "Model": model_name,
                **{k: round(v, 4) for k, v in metrics.items()},
                "MixedGenes_ROC_AUC": round(metrics_mixed["ROC_AUC"], 4),
                "MixedGenes_PR_AUC": round(metrics_mixed["PR_AUC"], 4),
            }
            rows.append(row)
            print(f"  {model_name:22s} | ROC-AUC: {row['ROC_AUC']:.4f} | PR-AUC: {row['PR_AUC']:.4f} | MCC: {row['MCC']:.4f} | Brier: {row['Brier']:.4f} | Mixed ROC-AUC: {row['MixedGenes_ROC_AUC']:.4f}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved Phase 5 baseline results to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
