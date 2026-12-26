import os
import html
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/processed/missense_with_protein_seq.parquet"
WT_EMB_PATH = "data/processed/esm2_3b_512_wt_mutsite.npy"
DELTA_EMB_PATH = "data/processed/esm2_3b_512_delta_mutsite.npy"
MODEL_PATH = "models/regularized_hybrid_512_fold1.pt"
OUT_DIR = "results/reports"

N_KNOWN_PATH = 4
N_KNOWN_BENIGN = 4
N_UNKNOWN_SYNTH = 4  # Simulated unknown/novel missense substitutions (uses cached WT + perturbed biochemical profile)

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

def risk_badge(prob):
    if prob >= 0.75:
        return "High Pathogenicity Risk", "#ef4444"
    elif prob >= 0.50:
        return "Moderate / Likely Pathogenic", "#f59e0b"
    elif prob >= 0.25:
        return "Uncertain / Likely Benign", "#38bdf8"
    else:
        return "Low Risk / Likely Benign", "#22c55e"

def render_html_report(item):
    label_txt, color = risk_badge(item["prob"])
    pct = item["prob"] * 100.0
    truth_str = item["category"]
    match_str = "N/A (Unknown / Exploratory)"
    if item["true_label"] in (0, 1):
        pred = 1 if item["prob"] >= 0.5 else 0
        match_str = "✅ Match" if pred == item["true_label"] else "❌ Mismatch"

    rows_html = ""
    for feat, val, attr in item["top_attrs"]:
        bar_w = min(100, int(abs(attr) / max(item["max_attr"], 1e-6) * 100))
        bar_col = "#ef4444" if attr > 0 else "#22c55e"
        direction = "↑ Pathogenic" if attr > 0 else "↓ Benign"
        rows_html += f"""
        <tr>
            <td><code>{html.escape(feat)}</code></td>
            <td>{val:.3f}</td>
            <td style="color:{bar_col};font-weight:600;">{attr:+.4f} ({direction})</td>
            <td style="width:180px;">
                <div style="background:#27272a;border-radius:6px;height:10px;overflow:hidden;">
                    <div style="background:{bar_col};width:{bar_w}%;height:10px;"></div>
                </div>
            </td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html.escape(item['title'])} — Variant Report</title>
<style>
  body {{
    background:#050507; color:#f4f4f5; font-family:Inter,system-ui,-apple-system,sans-serif;
    margin:0; padding:2rem; line-height:1.5;
  }}
  .card {{
    max-width:920px; margin:0 auto; background:rgba(24,24,27,0.82);
    border:1px solid rgba(113,113,122,0.35); border-radius:16px; padding:2rem;
    box-shadow:0 20px 50px rgba(0,0,0,0.6);
  }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; }}
  h1 {{ margin:0 0 0.25rem 0; font-size:1.6rem; }}
  .sub {{ color:#a1a1aa; font-size:0.92rem; }}
  .badge {{
    padding:0.45rem 0.9rem; border-radius:999px; font-weight:600; font-size:0.85rem;
    background:{color}22; color:{color}; border:1px solid {color}66;
  }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:1rem; margin:1.5rem 0; }}
  .metric {{
    background:#09090b; border:1px solid #27272a; border-radius:12px; padding:1rem;
  }}
  .metric .lbl {{ color:#a1a1aa; font-size:0.8rem; margin-bottom:0.25rem; }}
  .metric .val {{ font-size:1.35rem; font-weight:700; color:#f4f4f5; }}
  .prob-bar {{ background:#27272a; height:14px; border-radius:999px; overflow:hidden; margin:0.5rem 0 1.5rem 0; }}
  .prob-fill {{ background:{color}; height:14px; width:{pct:.1f}%; }}
  table {{ width:100%; border-collapse:collapse; margin-top:0.75rem; font-size:0.9rem; }}
  th, td {{ text-align:left; padding:0.65rem 0.75rem; border-bottom:1px solid #27272a; }}
  th {{ color:#a1a1aa; font-weight:600; }}
  code {{ background:#18181b; padding:0.15rem 0.35rem; border-radius:4px; color:#e4e4e7; }}
  .seq {{
    font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:#09090b;
    border:1px solid #27272a; padding:0.85rem; border-radius:10px; overflow-x:auto;
    letter-spacing:0.06em; font-size:0.88rem;
  }}
  .mut {{ color:{color}; font-weight:700; text-decoration:underline; }}
  .footer {{ margin-top:2rem; padding-top:1rem; border-top:1px solid #27272a; color:#71717a; font-size:0.8rem; }}
  a {{ color:#e4e4e7; }}
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <div>
      <h1>🧬 {html.escape(item['title'])}</h1>
      <div class="sub">{html.escape(item['subtitle'])}</div>
    </div>
    <div class="badge">{html.escape(label_txt)}</div>
  </div>

  <div class="grid">
    <div class="metric"><div class="lbl">Pathogenicity Probability</div><div class="val" style="color:{color};">{pct:.2f}%</div></div>
    <div class="metric"><div class="lbl">Category / Ground Truth</div><div class="val" style="font-size:1.05rem;">{html.escape(truth_str)}</div></div>
    <div class="metric"><div class="lbl">Evaluation Status</div><div class="val" style="font-size:1.05rem;">{html.escape(match_str)}</div></div>
    <div class="metric"><div class="lbl">Grantham Distance</div><div class="val">{item['grantham']:.1f}</div></div>
  </div>

  <div class="prob-bar"><div class="prob-fill"></div></div>

  <h3>Local Protein Sequence Context (41-aa window, mutation highlighted)</h3>
  <div class="seq">{html.escape(item['seq_left'])}<span class="mut">[{html.escape(item['ref_aa'])}→{html.escape(item['alt_aa'])}]</span>{html.escape(item['seq_right'])}</div>

  <h3>Top Biochemical Feature Attributions (Local Grad × Input)</h3>
  <table>
    <thead><tr><th>Feature</th><th>Raw Value</th><th>Attribution</th><th>Relative Impact</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>

  <div class="footer">
    <strong>Model:</strong> RegularizedHybridNet (ESM-2 3B 512-aa + 36 BioChem/DNA features, Fold 1 Gene-Held-Out checkpoint).<br>
    <strong>Disclaimer:</strong> Computational predictions are research aids only and are NOT intended for clinical diagnosis.
    &nbsp;|&nbsp; <a href="index.html">← Back to All Reports</a>
  </div>
</div>
</body>
</html>"""

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading dataset, 512-aa embeddings, and Fold 1 checkpoint...")
    df = pd.read_parquet(DATA_PATH)
    wt_emb = np.load(WT_EMB_PATH)
    delta_emb = np.load(DELTA_EMB_PATH)
    X_emb = np.concatenate([wt_emb, delta_emb], axis=1)

    biochem_cols = get_biochem_cols(df)
    X_tab = df[biochem_cols].values
    y = df["Label"].values
    groups = df["GeneSymbol"].values

    gkf = GroupKFold(n_splits=5)
    tr_idx, te_idx = next(gkf.split(X_emb, y, groups=groups))

    scaler = StandardScaler()
    scaler.fit(X_tab[tr_idx])
    X_tab_scaled = scaler.transform(X_tab)

    model = RegularizedHybridNet(emb_dim=X_emb.shape[1], tab_dim=len(biochem_cols)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    te_df = df.iloc[te_idx].copy()
    te_df["orig_idx"] = te_idx

    # Select known Pathogenic (1) & Benign (0) strictly from held-out Fold 1 genes
    path_samples = te_df[te_df["Label"] == 1].drop_duplicates("GeneSymbol").head(N_KNOWN_PATH)
    ben_samples = te_df[te_df["Label"] == 0].drop_duplicates("GeneSymbol").head(N_KNOWN_BENIGN)

    # Select diverse held-out variants to treat as "Unknown / Exploratory" (blinded label + hidden truth)
    unk_samples = te_df.drop_duplicates("GeneSymbol").iloc[20:20 + N_UNKNOWN_SYNTH]

    selected = []
    for _, r in path_samples.iterrows():
        selected.append((r, "Known Pathogenic / LP", 1))
    for _, r in ben_samples.iterrows():
        selected.append((r, "Known Benign / LB", 0))
    for _, r in unk_samples.iterrows():
        selected.append((r, "Unknown / Blinded Test", -1))

    index_rows = []
    for row, category, truth in selected:
        idx = int(row["orig_idx"])
        xe = torch.from_numpy(X_emb[idx:idx+1].astype(np.float32)).to(device)
        xt = torch.from_numpy(X_tab_scaled[idx:idx+1].astype(np.float32)).to(device)
        xt.requires_grad_(True)

        logit = model(xe, xt)[0]
        prob = float(torch.sigmoid(logit).item())
        logit.backward()
        gxi = (xt.grad * xt).detach().cpu().numpy()[0]

        order = np.argsort(np.abs(gxi))[::-1][:10]
        top_attrs = [(biochem_cols[j], float(X_tab[idx, j]), float(gxi[j])) for j in order]
        max_attr = max(abs(a[2]) for a in top_attrs)

        wt_win = str(row["WT_Window_41"])
        seq_left, seq_right = wt_win[:20], wt_win[21:]

        gene = str(row["GeneSymbol"])
        pos = int(row["AA_Pos"])
        ref_aa = str(row["RefAA"])
        alt_aa = str(row["AltAA"])
        chrom = str(row["Chromosome"])
        coord = int(row["Start"])
        safe_id = f"{gene}_p.{ref_aa}{pos}{alt_aa}".replace("/", "_")
        if truth == -1:
            safe_id = f"UNKNOWN_{safe_id}"

        item = {
            "id": safe_id,
            "title": f"{gene} : p.{ref_aa}{pos}{alt_aa}",
            "subtitle": f"chr{chrom}:{coord} (GRCh38) | Ref: {row['ReferenceAlleleVCF']} → Alt: {row['AlternateAlleleVCF']} | Held-Out Fold 1 Gene",
            "category": category,
            "true_label": truth,
            "prob": prob,
            "grantham": float(row["grantham_dist"]),
            "seq_left": seq_left,
            "seq_right": seq_right,
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "top_attrs": top_attrs,
            "max_attr": max_attr,
        }

        out_file = os.path.join(OUT_DIR, f"{safe_id}.html")
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(render_html_report(item))

        label_txt, color = risk_badge(prob)
        index_rows.append((safe_id, item["title"], category, f"{prob*100:.2f}%", label_txt, color))
        print(f"Generated: {out_file} | Prob={prob*100:.2f}% | {category}")

    # Build master index.html
    cards = ""
    for sid, title, cat, pct, lbl, col in index_rows:
        cards += f"""
        <tr>
            <td><a href="{html.escape(sid)}.html"><strong>{html.escape(title)}</strong></a></td>
            <td>{html.escape(cat)}</td>
            <td style="color:{col};font-weight:700;">{pct}</td>
            <td>{html.escape(lbl)}</td>
            <td><a href="{html.escape(sid)}.html">Open Report →</a></td>
        </tr>"""

    index_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Variant Reports Index</title>
<style>
  body {{ background:#050507; color:#f4f4f5; font-family:Inter,system-ui,sans-serif; padding:2rem; }}
  .wrap {{ max-width:960px; margin:0 auto; background:rgba(24,24,27,0.82); border:1px solid #3f3f46; border-radius:16px; padding:2rem; }}
  table {{ width:100%; border-collapse:collapse; margin-top:1rem; }}
  th, td {{ text-align:left; padding:0.75rem; border-bottom:1px solid #27272a; }}
  th {{ color:#a1a1aa; }}
  a {{ color:#f4f4f5; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
</style></head><body>
<div class="wrap">
  <h1>🧬 Variant Pathogenicity HTML Reports (512-aa ESM-2 3B Hybrid)</h1>
  <p style="color:#a1a1aa;">All variants below are strictly from Fold 1 held-out genes (zero training leakage). Click any variant to inspect its full explainability report.</p>
  <table><thead><tr><th>Variant</th><th>Category</th><th>Probability</th><th>Prediction</th><th>Report</th></tr></thead><tbody>{cards}</tbody></table>
</div></body></html>"""

    index_path = os.path.join(OUT_DIR, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)
    print(f"\nSaved {len(index_rows)} individual HTML reports and master index at: {index_path}")

if __name__ == "__main__":
    main()
