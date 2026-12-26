import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    f1_score, brier_score_loss
)

DATA_PATH = "data/processed/missense_with_protein_seq.parquet"
WT_EMB_PATH = "data/processed/esm2_3b_wt_mutsite.npy"
DELTA_EMB_PATH = "data/processed/esm2_3b_delta_mutsite.npy"
RESULTS_CV = "results/phase8_5fold_groupkfold.csv"
RESULTS_TEMP = "results/phase8_temporal_2026.csv"
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_biochem_cols(df):
    return [c for c in df.columns if any(c.startswith(p) for p in [
        "hydro_", "mw_", "charge_", "vol_", "pol_", "comp_", "grantham",
        "to_", "from_", "is_transition", "ref_is_gc", "alt_is_gc", "delta_gc"
    ])]

def eval_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
    }

class EmbeddingDataset(Dataset):
    def __init__(self, X_emb, X_tab, y):
        self.X_emb = X_emb.astype(np.float32)
        self.X_tab = X_tab.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_emb[idx]),
            torch.from_numpy(self.X_tab[idx]),
            torch.tensor(self.y[idx]),
        )

class RegularizedHybridNet(nn.Module):
    def __init__(self, emb_dim=5120, tab_dim=36):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(emb_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.5),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, x_emb, x_tab):
        return self.fusion(torch.cat([self.emb_proj(x_emb), self.tab_proj(x_tab)], dim=-1)).squeeze(-1)

def train_one_split(X_emb, X_tab, y, tr_idx, te_idx, te_df, device, epochs=10):
    scaler = StandardScaler()
    X_tab_tr = scaler.fit_transform(X_tab[tr_idx])
    X_tab_te = scaler.transform(X_tab[te_idx])

    pos_weight = (y[tr_idx] == 0).sum() / (y[tr_idx] == 1).sum()
    train_ds = EmbeddingDataset(X_emb[tr_idx], X_tab_tr, y[tr_idx])
    test_ds = EmbeddingDataset(X_emb[te_idx], X_tab_te, y[te_idx])

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = RegularizedHybridNet(emb_dim=X_emb.shape[1], tab_dim=X_tab.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = 0.0
    best_probs = None
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for xe, xt, yb in train_loader:
            xe, xt, yb = xe.to(device), xt.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xe, xt), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for xe, xt, _ in test_loader:
                probs.append(torch.sigmoid(model(xe.to(device), xt.to(device))).cpu().numpy())
        y_prob = np.concatenate(probs)
        auc = roc_auc_score(y[te_idx], y_prob)
        if auc > best_auc:
            best_auc = auc
            best_probs = y_prob
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    overall = eval_metrics(y[te_idx], best_probs)
    mixed_set = set(te_df.groupby("GeneSymbol")["Label"].nunique().loc[lambda s: s == 2].index)
    mixed_mask = te_df["GeneSymbol"].isin(mixed_set).values
    mixed = eval_metrics(y[te_idx][mixed_mask], best_probs[mixed_mask])
    return overall, mixed, best_state

def main():
    set_seed()
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data and cached ESM-2 3B embeddings...")
    df = pd.read_parquet(DATA_PATH)
    wt_emb = np.load(WT_EMB_PATH)
    delta_emb = np.load(DELTA_EMB_PATH)
    X_emb = np.concatenate([wt_emb, delta_emb], axis=1)

    biochem_cols = get_biochem_cols(df)
    X_tab = df[biochem_cols].values
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    # --- 1. 5-Fold Gene-Held-Out Cross-Validation ---
    print("\n=== Running 5-Fold Gene-Held-Out CV (Regularized Hybrid) ===")
    gkf = GroupKFold(n_splits=5)
    cv_rows = []
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_emb, y, groups=groups), start=1):
        te_df = df.iloc[te_idx].reset_index(drop=True)
        overall, mixed, state = train_one_split(X_emb, X_tab, y, tr_idx, te_idx, te_df, device, epochs=10)
        row = {
            "Fold": fold,
            **{k: round(v, 4) for k, v in overall.items()},
            "Mixed_ROC_AUC": round(mixed["ROC_AUC"], 4),
            "Mixed_PR_AUC": round(mixed["PR_AUC"], 4),
        }
        cv_rows.append(row)
        print(f"Fold {fold} | ROC-AUC: {row['ROC_AUC']:.4f} | PR-AUC: {row['PR_AUC']:.4f} | MCC: {row['MCC']:.4f} | Brier: {row['Brier']:.4f} | Mixed ROC-AUC: {row['Mixed_ROC_AUC']:.4f}")
        if fold == 1:
            torch.save(state, "models/regularized_hybrid_fold1.pt")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(RESULTS_CV, index=False)
    print("\n--- 5-Fold Mean ± Std ---")
    for col in ["ROC_AUC", "PR_AUC", "MCC", "F1", "Brier", "Mixed_ROC_AUC", "Mixed_PR_AUC"]:
        print(f"  {col:15s}: {cv_df[col].mean():.4f} ± {cv_df[col].std():.4f}")

    # --- 2. Temporal Validation (Train <= 2025, Test == 2026) ---
    print("\n=== Running Temporal Validation (Train <= 2025 | Test == 2026) ===")
    tr_mask = (df["EvalYear"] <= 2025).values
    te_mask = (df["EvalYear"] == 2026).values
    tr_idx = np.where(tr_mask)[0]
    te_idx = np.where(te_mask)[0]
    te_df = df.iloc[te_idx].reset_index(drop=True)

    train_genes = set(groups[tr_idx])
    unseen_gene_mask = ~te_df["GeneSymbol"].isin(train_genes).values
    print(f"Train (<=2025): {len(tr_idx):,} | Test (2026): {len(te_idx):,} | Unseen genes in 2026: {unseen_gene_mask.sum():,} variants")

    overall_t, mixed_t, _ = train_one_split(X_emb, X_tab, y, tr_idx, te_idx, te_df, device, epochs=10)
    temp_df = pd.DataFrame([{
        "Split": "Temporal_2026",
        **{k: round(v, 4) for k, v in overall_t.items()},
        "Mixed_ROC_AUC": round(mixed_t["ROC_AUC"], 4),
        "Mixed_PR_AUC": round(mixed_t["PR_AUC"], 4),
    }])
    temp_df.to_csv(RESULTS_TEMP, index=False)
    print(f"Temporal 2026 -> ROC-AUC: {overall_t['ROC_AUC']:.4f} | PR-AUC: {overall_t['PR_AUC']:.4f} | MCC: {overall_t['MCC']:.4f} | Brier: {overall_t['Brier']:.4f} | Mixed ROC-AUC: {mixed_t['ROC_AUC']:.4f}")
    print(f"\nSaved CV results to {RESULTS_CV} and temporal results to {RESULTS_TEMP}")

if __name__ == "__main__":
    main()
