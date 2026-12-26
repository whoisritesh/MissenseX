import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

DATA_PATH = "data/processed/missense_with_protein_seq.parquet"
WT_EMB_PATH = "data/processed/esm2_3b_wt_mutsite.npy"
DELTA_EMB_PATH = "data/processed/esm2_3b_delta_mutsite.npy"
MODEL_PATH = "models/regularized_hybrid_fold1.pt"
OUT_ABLATION = "results/phase9_modality_ablation.csv"
OUT_ATTRIB = "results/phase9_biochem_attribution.csv"

def get_biochem_cols(df):
    return [c for c in df.columns if any(c.startswith(p) for p in [
        "hydro_", "mw_", "charge_", "vol_", "pol_", "comp_", "grantham",
        "to_", "from_", "is_transition", "ref_is_gc", "alt_is_gc", "delta_gc"
    ])]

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

@torch.no_grad()
def predict(model, X_emb, X_tab, device, batch_size=1024):
    probs = []
    for i in range(0, len(X_emb), batch_size):
        xe = torch.from_numpy(X_emb[i:i+batch_size].astype(np.float32)).to(device)
        xt = torch.from_numpy(X_tab[i:i+batch_size].astype(np.float32)).to(device)
        probs.append(torch.sigmoid(model(xe, xt)).cpu().numpy())
    return np.concatenate(probs)

def main():
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data, embeddings, and Fold 1 checkpoint...")
    df = pd.read_parquet(DATA_PATH)
    wt_emb = np.load(WT_EMB_PATH)
    delta_emb = np.load(DELTA_EMB_PATH)
    X_emb = np.concatenate([wt_emb, delta_emb], axis=1)

    biochem_cols = get_biochem_cols(df)
    X_tab = df[biochem_cols].values
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    # Reproduce exact Fold 1 gene-held-out split
    gkf = GroupKFold(n_splits=5)
    tr_idx, te_idx = next(gkf.split(X_emb, y, groups=groups))

    scaler = StandardScaler()
    scaler.fit(X_tab[tr_idx])
    X_tab_te = scaler.transform(X_tab[te_idx])
    X_emb_te = X_emb[te_idx].copy()
    y_te = y[te_idx]

    model = RegularizedHybridNet(emb_dim=X_emb.shape[1], tab_dim=len(biochem_cols)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # --- 1. Modality Ablation (Zero-Masking) ---
    print("\n=== 1. Modality Ablation (Fold 1 Held-Out Genes) ===")
    conditions = {
        "Full_Model (WT + Delta + BioChem)": (X_emb_te, X_tab_te),
        "Drop_BioChem (WT + Delta only)": (X_emb_te, np.zeros_like(X_tab_te)),
        "Drop_Delta_ESM2 (WT + BioChem only)": (
            np.concatenate([X_emb_te[:, :2560], np.zeros((len(y_te), 2560), dtype=X_emb_te.dtype)], axis=1),
            X_tab_te
        ),
        "Drop_WT_ESM2 (Delta + BioChem only)": (
            np.concatenate([np.zeros((len(y_te), 2560), dtype=X_emb_te.dtype), X_emb_te[:, 2560:]], axis=1),
            X_tab_te
        ),
        "BioChem_Only (Zero all ESM-2)": (np.zeros_like(X_emb_te), X_tab_te),
    }

    ablation_rows = []
    base_auc = None
    for name, (xe, xt) in conditions.items():
        probs = predict(model, xe, xt, device)
        auc = roc_auc_score(y_te, probs)
        pr_auc = average_precision_score(y_te, probs)
        brier = brier_score_loss(y_te, probs)
        if base_auc is None:
            base_auc = auc
        drop = auc - base_auc
        ablation_rows.append({
            "Condition": name,
            "ROC_AUC": round(auc, 4),
            "Delta_ROC_AUC": round(drop, 4),
            "PR_AUC": round(pr_auc, 4),
            "Brier": round(brier, 4),
        })
        print(f"  {name:38s} | ROC-AUC: {auc:.4f} ({drop:+.4f}) | PR-AUC: {pr_auc:.4f} | Brier: {brier:.4f}")

    pd.DataFrame(ablation_rows).to_csv(OUT_ABLATION, index=False)

    # --- 2. Gradient x Input Attribution for Biochemical Features ---
    print("\n=== 2. Top 12 Biochemical Features (Mean |Grad x Input| on Held-Out Genes) ===")
    xe_t = torch.from_numpy(X_emb_te.astype(np.float32)).to(device)
    xt_t = torch.from_numpy(X_tab_te.astype(np.float32)).to(device)
    xt_t.requires_grad_(True)

    logits = model(xe_t, xt_t)
    logits.sum().backward()
    grad_x_input = (xt_t.grad * xt_t).detach().cpu().numpy()

    mean_abs = np.abs(grad_x_input).mean(axis=0)
    mean_signed_path = grad_x_input[y_te == 1].mean(axis=0)
    mean_signed_ben = grad_x_input[y_te == 0].mean(axis=0)

    attrib_df = pd.DataFrame({
        "Feature": biochem_cols,
        "Mean_Abs_Attribution": mean_abs,
        "Mean_Signed_Pathogenic": mean_signed_path,
        "Mean_Signed_Benign": mean_signed_ben,
    }).sort_values("Mean_Abs_Attribution", ascending=False).reset_index(drop=True)

    attrib_df.to_csv(OUT_ATTRIB, index=False)
    for _, r in attrib_df.head(12).iterrows():
        print(f"  {r['Feature']:20s} | |Attr|: {r['Mean_Abs_Attribution']:.4f} | Path: {r['Mean_Signed_Pathogenic']:+.4f} | Benign: {r['Mean_Signed_Benign']:+.4f}")

    print(f"\nSaved ablation table to {OUT_ABLATION} and attributions to {OUT_ATTRIB}")

if __name__ == "__main__":
    main()
