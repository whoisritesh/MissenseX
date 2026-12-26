import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    f1_score, brier_score_loss
)

INPUT_PATH = "data/processed/missense_with_protein_seq.parquet"
RESULTS_PATH = "results/phase6_cnn_metrics.csv"
MODEL_PATH = "models/protein_cnn_best.pt"
SEED = 42

AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY-"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_VOCAB)}

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def one_hot_encode(seq, length=41):
    arr = np.zeros((len(AA_VOCAB), length), dtype=np.float32)
    for i, ch in enumerate(seq[:length]):
        idx = AA_TO_IDX.get(ch, 20)  # unknown/padding -> '-'
        arr[idx, i] = 1.0
    return arr

class VariantSeqDataset(Dataset):
    def __init__(self, wt_seqs, mt_seqs, labels):
        self.wt_seqs = wt_seqs
        self.mt_seqs = mt_seqs
        self.labels = labels.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        wt = one_hot_encode(self.wt_seqs[idx])
        mt = one_hot_encode(self.mt_seqs[idx])
        diff = mt - wt
        x = np.concatenate([wt, mt, diff], axis=0)  # (63, 41)
        return torch.from_numpy(x), torch.tensor(self.labels[idx])

class ProteinContextCNN(nn.Module):
    def __init__(self, in_channels=63):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)

def eval_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
    }

def main():
    set_seed()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ProteinContextCNN on: {device}")

    df = pd.read_parquet(INPUT_PATH)
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, y, groups=groups))

    tr_df = df.iloc[tr_idx].reset_index(drop=True)
    te_df = df.iloc[te_idx].reset_index(drop=True)
    print(f"Gene-held-out split -> Train: {len(tr_df):,} ({tr_df['GeneSymbol'].nunique():,} genes) | Test: {len(te_df):,} ({te_df['GeneSymbol'].nunique():,} genes)")

    train_ds = VariantSeqDataset(tr_df["WT_Window_41"].values, tr_df["MT_Window_41"].values, tr_df["Label"].values)
    test_ds = VariantSeqDataset(te_df["WT_Window_41"].values, te_df["MT_Window_41"].values, te_df["Label"].values)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=4, pin_memory=True)

    model = ProteinContextCNN().to(device)
    pos_weight = torch.tensor([(tr_df["Label"] == 0).sum() / (tr_df["Label"] == 1).sum()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    best_auc = 0.0
    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        scheduler.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for xb, _ in test_loader:
                probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
        y_prob = np.concatenate(probs)
        m = eval_metrics(te_df["Label"].values, y_prob)

        if m["ROC_AUC"] > best_auc:
            best_auc = m["ROC_AUC"]
            torch.save(model.state_dict(), MODEL_PATH)

        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_ds):.4f} | ROC-AUC: {m['ROC_AUC']:.4f} | PR-AUC: {m['PR_AUC']:.4f} | MCC: {m['MCC']:.4f} | Brier: {m['Brier']:.4f}")

    # Load best checkpoint and evaluate on mixed genes
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in test_loader:
            probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    y_prob = np.concatenate(probs)

    overall = eval_metrics(te_df["Label"].values, y_prob)
    mixed_set = set(te_df.groupby("GeneSymbol")["Label"].nunique().loc[lambda s: s == 2].index)
    mixed_mask = te_df["GeneSymbol"].isin(mixed_set).values
    mixed = eval_metrics(te_df["Label"].values[mixed_mask], y_prob[mixed_mask])

    print("\n--- Best ProteinContextCNN (Gene-Held-Out) ---")
    print(f"Overall -> ROC-AUC: {overall['ROC_AUC']:.4f} | PR-AUC: {overall['PR_AUC']:.4f} | MCC: {overall['MCC']:.4f} | Brier: {overall['Brier']:.4f}")
    print(f"Mixed   -> ROC-AUC: {mixed['ROC_AUC']:.4f} | PR-AUC: {mixed['PR_AUC']:.4f}")

    res = pd.DataFrame([{
        "Split": "GeneHeldOut_80_20",
        "Model": "ProteinContextCNN",
        **{k: round(v, 4) for k, v in overall.items()},
        "MixedGenes_ROC_AUC": round(mixed["ROC_AUC"], 4),
        "MixedGenes_PR_AUC": round(mixed["PR_AUC"], 4),
    }])
    res.to_csv(RESULTS_PATH, index=False)
    print(f"Saved results to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
