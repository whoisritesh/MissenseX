import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    f1_score, brier_score_loss
)

DATA_PATH = "data/processed/missense_with_protein_seq.parquet"
WT_EMB_PATH = "data/processed/esm2_3b_wt_mutsite.npy"
DELTA_EMB_PATH = "data/processed/esm2_3b_delta_mutsite.npy"
RESULTS_PATH = "results/phase6_7_esm2_hybrid_metrics.csv"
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

class ESM2MLP(nn.Module):
    def __init__(self, emb_dim=5120):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x_emb, x_tab=None):
        return self.net(x_emb).squeeze(-1)

class HybridESM2BioChem(nn.Module):
    def __init__(self, emb_dim=5120, tab_dim=36):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(512 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_emb, x_tab):
        h_e = self.emb_proj(x_emb)
        h_t = self.tab_proj(x_tab)
        return self.fusion(torch.cat([h_e, h_t], dim=-1)).squeeze(-1)

def train_and_eval(name, model, train_loader, test_loader, te_df, pos_weight, device, ckpt_path, epochs=12):
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = 0.0
    print(f"\n=== Training {name} ===")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xe, xt, yb in train_loader:
            xe, xt, yb = xe.to(device), xt.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xe, xt), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        scheduler.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for xe, xt, _ in test_loader:
                probs.append(torch.sigmoid(model(xe.to(device), xt.to(device))).cpu().numpy())
        y_prob = np.concatenate(probs)
        m = eval_metrics(te_df["Label"].values, y_prob)

        if m["ROC_AUC"] > best_auc:
            best_auc = m["ROC_AUC"]
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_loader.dataset):.4f} | ROC-AUC: {m['ROC_AUC']:.4f} | PR-AUC: {m['PR_AUC']:.4f} | MCC: {m['MCC']:.4f} | Brier: {m['Brier']:.4f}")

    # Load best checkpoint and evaluate overall + mixed genes
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    probs = []
    with torch.no_grad():
        for xe, xt, _ in test_loader:
            probs.append(torch.sigmoid(model(xe.to(device), xt.to(device))).cpu().numpy())
    y_prob = np.concatenate(probs)

    overall = eval_metrics(te_df["Label"].values, y_prob)
    mixed_set = set(te_df.groupby("GeneSymbol")["Label"].nunique().loc[lambda s: s == 2].index)
    mixed_mask = te_df["GeneSymbol"].isin(mixed_set).values
    mixed = eval_metrics(te_df["Label"].values[mixed_mask], y_prob[mixed_mask])

    print(f"--- Best {name} ---")
    print(f"Overall -> ROC-AUC: {overall['ROC_AUC']:.4f} | PR-AUC: {overall['PR_AUC']:.4f} | MCC: {overall['MCC']:.4f} | Brier: {overall['Brier']:.4f}")
    print(f"Mixed   -> ROC-AUC: {mixed['ROC_AUC']:.4f} | PR-AUC: {mixed['PR_AUC']:.4f}")

    return {
        "Split": "GeneHeldOut_80_20",
        "Model": name,
        **{k: round(v, 4) for k, v in overall.items()},
        "MixedGenes_ROC_AUC": round(mixed["ROC_AUC"], 4),
        "MixedGenes_PR_AUC": round(mixed["PR_AUC"], 4),
    }

def main():
    set_seed()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading metadata and cached ESM-2 3B embeddings...")
    df = pd.read_parquet(DATA_PATH)
    wt_emb = np.load(WT_EMB_PATH)
    delta_emb = np.load(DELTA_EMB_PATH)
    X_emb = np.concatenate([wt_emb, delta_emb], axis=1)  # (63049, 5120)

    biochem_cols = get_biochem_cols(df)
    X_tab = df[biochem_cols].values
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, y, groups=groups))

    # Fit scaler strictly on training split to prevent leakage
    scaler = StandardScaler()
    X_tab_tr = scaler.fit_transform(X_tab[tr_idx])
    X_tab_te = scaler.transform(X_tab[te_idx])

    te_df = df.iloc[te_idx].reset_index(drop=True)
    pos_weight = (y[tr_idx] == 0).sum() / (y[tr_idx] == 1).sum()

    train_ds = EmbeddingDataset(X_emb[tr_idx], X_tab_tr, y[tr_idx])
    test_ds = EmbeddingDataset(X_emb[te_idx], X_tab_te, y[te_idx])

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    rows = []
    rows.append(train_and_eval(
        "ESM2_3B_MLP", ESM2MLP(emb_dim=X_emb.shape[1]),
        train_loader, test_loader, te_df, pos_weight, device,
        "models/esm2_3b_mlp_best.pt", epochs=12
    ))
    rows.append(train_and_eval(
        "Hybrid_ESM2_3B_BioChem", HybridESM2BioChem(emb_dim=X_emb.shape[1], tab_dim=len(biochem_cols)),
        train_loader, test_loader, te_df, pos_weight, device,
        "models/hybrid_esm2_3b_biochem_best.pt", epochs=12
    ))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved Phase 6/7 results to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
