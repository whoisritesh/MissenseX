import os
import sys
import gzip
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, os.path.abspath("."))
from src.visualization.html_reporter import generate_html_reports, risk_badge

DATA_PATH = "data/processed/missense_with_protein_seq.parquet"
UNIPROT_FASTA = "data/raw/uniprot_human_reviewed.fasta.gz"
MODEL_PATH = "models/regularized_hybrid_512_fold1.pt"
MODEL_NAME = "facebook/esm2_t36_3B_UR50D"
WIN_LEN = 512

# Amino acid biochemical scales
HYDRO = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,"H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,"T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}
MW    = {"A":89.1,"R":174.2,"N":132.1,"D":133.1,"C":121.2,"Q":146.2,"E":147.1,"G":75.1,"H":155.2,"I":131.2,"L":131.2,"K":146.2,"M":149.2,"F":165.2,"P":115.1,"S":105.1,"T":119.1,"W":204.2,"Y":181.2,"V":117.1}
CHG   = {"A":0,"R":1,"N":0,"D":-1,"C":0,"Q":0,"E":-1,"G":0,"H":0.1,"I":0,"L":0,"K":1,"M":0,"F":0,"P":0,"S":0,"T":0,"W":0,"Y":0,"V":0}
VOL   = {"A":31,"R":124,"N":56,"D":54,"C":55,"Q":85,"E":83,"G":3,"H":96,"I":111,"L":111,"K":119,"M":105,"F":132,"P":32.5,"S":32,"T":61,"W":170,"Y":136,"V":84}
POL   = {"A":8.1,"R":10.5,"N":11.6,"D":13.0,"C":5.5,"Q":10.5,"E":12.3,"G":9.0,"H":10.4,"I":5.2,"L":4.9,"K":11.3,"M":5.7,"F":5.2,"P":8.0,"S":9.2,"T":8.6,"W":5.4,"Y":6.2,"V":5.9}
COMP  = {"A":0.0,"R":0.65,"N":1.33,"D":1.38,"C":2.75,"Q":0.89,"E":0.92,"G":0.74,"H":0.58,"I":0.0,"L":0.0,"K":0.33,"M":0.0,"F":0.0,"P":0.39,"S":1.42,"T":0.71,"W":0.13,"Y":0.20,"V":0.0}

def get_biochem_cols(df):
    return [c for c in df.columns if any(c.startswith(p) for p in [
        "hydro_", "mw_", "charge_", "vol_", "pol_", "comp_", "grantham",
        "to_", "from_", "is_transition", "ref_is_gc", "alt_is_gc", "delta_gc"
    ])]

def compute_biochem_dict(ref_aa, alt_aa, ref_nt="C", alt_nt="T"):
    d = {}
    for prefix, tbl in [("hydro", HYDRO), ("mw", MW), ("charge", CHG), ("vol", VOL), ("pol", POL), ("comp", COMP)]:
        r, a = tbl[ref_aa], tbl[alt_aa]
        d[f"{prefix}_ref"] = r
        d[f"{prefix}_alt"] = a
        d[f"{prefix}_delta"] = a - r
        d[f"{prefix}_abs_delta"] = abs(a - r)
    dc, dp, dv = d["comp_delta"], d["pol_delta"], d["vol_delta"]
    d["grantham_dist"] = float(50.723 * np.sqrt(1.833 * dc**2 + 0.1018 * dp**2 + 0.000399 * dv**2))
    d["charge_flip"] = 1.0 if (d["charge_ref"] * d["charge_alt"] < 0) else 0.0
    for aa, name in [("P", "proline"), ("G", "glycine"), ("C", "cysteine")]:
        d[f"from_{name}"] = 1.0 if ref_aa == aa else 0.0
        d[f"to_{name}"] = 1.0 if alt_aa == aa else 0.0
    purines = {"A", "G"}
    pyrimidines = {"C", "T"}
    r_nt, a_nt = ref_nt.upper(), alt_nt.upper()
    is_ti = (r_nt in purines and a_nt in purines) or (r_nt in pyrimidines and a_nt in pyrimidines)
    d["is_transition"] = 1.0 if is_ti else 0.0
    d["ref_is_gc"] = 1.0 if r_nt in {"G", "C"} else 0.0
    d["alt_is_gc"] = 1.0 if a_nt in {"G", "C"} else 0.0
    d["delta_gc"] = d["alt_is_gc"] - d["ref_is_gc"]
    return d

def find_uniprot_seq(gene_symbol, fasta_path=UNIPROT_FASTA):
    gene_upper = gene_symbol.upper()
    best_seq = None
    cur_gene, chunks = None, []
    def commit():
        nonlocal best_seq
        if cur_gene == gene_upper and chunks:
            s = "".join(chunks)
            if best_seq is None or len(s) > len(best_seq):
                best_seq = s
    with gzip.open(fasta_path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                commit()
                chunks, cur_gene = [], None
                for tok in line.split():
                    if tok.startswith("GN="):
                        cur_gene = tok.split("=", 1)[1].upper()
                        break
            else:
                chunks.append(line)
        commit()
    return best_seq

def crop_window(seq, pos_1idx, alt_aa=None, win_len=WIN_LEN):
    pos = int(pos_1idx) - 1
    L = len(seq)
    if L <= win_len:
        start, end = 0, L
    else:
        start = max(0, pos - win_len // 2)
        end = start + win_len
        if end > L:
            end = L
            start = max(0, L - win_len)
    sub = list(seq[start:end])
    mut_idx = pos - start
    if alt_aa is not None:
        sub[mut_idx] = alt_aa
    return "".join(sub), mut_idx

def get_41_window(seq, pos_1idx):
    pos = int(pos_1idx) - 1
    left = seq[max(0, pos - 20):pos].rjust(20, "-")
    right = seq[pos + 1:pos + 21].ljust(20, "-")
    return left, right

class RegularizedHybridNet(nn.Module):
    def __init__(self, emb_dim=5120, tab_dim=36):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(emb_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.5)
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2)
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.4), nn.Linear(128, 1)
        )

    def forward(self, x_emb, x_tab):
        return self.fusion(torch.cat([self.emb_proj(x_emb), self.tab_proj(x_tab)], dim=-1)).squeeze(-1)

def main():
    parser = argparse.ArgumentParser(description="CLI Variant Pathogenicity Predictor (ESM-2 3B 512-aa + BioChem)")
    parser.add_argument("--gene", type=str, help="Gene symbol (e.g. RYR1, TP53, BRCA1)")
    parser.add_argument("--pos", type=int, help="1-based amino acid position (e.g. 3981)")
    parser.add_argument("--ref", type=str, help="Reference amino acid (1-letter, e.g. H)")
    parser.add_argument("--alt", type=str, help="Alternate amino acid (1-letter, e.g. Y)")
    parser.add_argument("--ref-nt", type=str, default="C", help="Reference nucleotide (default: C)")
    parser.add_argument("--alt-nt", type=str, default="T", help="Alternate nucleotide (default: T)")
    parser.add_argument("--out-dir", type=str, default="results/reports", help="Directory for HTML report")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML report generation")
    args = parser.parse_args()

    gene = (args.gene or input("Gene symbol (e.g. RYR1): ")).strip().upper()
    pos = args.pos if args.pos is not None else int(input("1-based AA position (e.g. 3981): ").strip())
    ref_aa = (args.ref or input("Reference AA (1-letter, e.g. H): ")).strip().upper()
    alt_aa = (args.alt or input("Alternate AA (1-letter, e.g. Y): ")).strip().upper()
    ref_nt = args.ref_nt.upper()
    alt_nt = args.alt_nt.upper()

    if ref_aa not in HYDRO or alt_aa not in HYDRO:
        raise ValueError(f"Invalid amino acids: {ref_aa} -> {alt_aa}. Use standard 1-letter codes.")

    print(f"\n[1/4] Fetching Swiss-Prot sequence for {gene}...")
    seq = find_uniprot_seq(gene)
    if seq is None:
        raise ValueError(f"Gene '{gene}' not found in {UNIPROT_FASTA}.")
    if pos < 1 or pos > len(seq):
        raise ValueError(f"Position {pos} is out of range for {gene} (length {len(seq)} aa).")
    if seq[pos - 1] != ref_aa:
        print(f"  [Warning] Canonical Swiss-Prot residue at {gene}:{pos} is '{seq[pos - 1]}', you entered '{ref_aa}'. Proceeding with your input.")

    wt_win, mut_idx = crop_window(seq, pos, alt_aa=None)
    mt_win, _ = crop_window(seq, pos, alt_aa=alt_aa)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[2/4] Extracting 512-aa ESM-2 3B embeddings on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm_model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(device)
    esm_model.eval()
    with torch.no_grad():
        inputs = tokenizer([wt_win, mt_win], return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        hidden = esm_model(**inputs).last_hidden_state
        wt_emb = hidden[0, mut_idx + 1, :].float().cpu().numpy()
        mt_emb = hidden[1, mut_idx + 1, :].float().cpu().numpy()
    x_emb_np = np.concatenate([wt_emb, mt_emb - wt_emb])[None, :].astype(np.float32)

    print("[3/4] Computing 36 biochemical features & running RegularizedHybridNet...")
    df_meta = pd.read_parquet(DATA_PATH)
    biochem_cols = get_biochem_cols(df_meta)
    gkf = GroupKFold(n_splits=5)
    tr_idx, _ = next(gkf.split(df_meta, df_meta["Label"].values, groups=df_meta["GeneSymbol"].values))
    scaler = StandardScaler().fit(df_meta[biochem_cols].values[tr_idx])

    bdict = compute_biochem_dict(ref_aa, alt_aa, ref_nt, alt_nt)
    raw_vec = np.array([bdict[c] for c in biochem_cols], dtype=np.float32)[None, :]
    scaled_vec = scaler.transform(raw_vec).astype(np.float32)

    model = RegularizedHybridNet(emb_dim=5120, tab_dim=len(biochem_cols)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    xe = torch.from_numpy(x_emb_np).to(device)
    xt = torch.from_numpy(scaled_vec).to(device)
    xt.requires_grad_(True)
    logit = model(xe, xt)[0]
    prob = float(torch.sigmoid(logit).item())
    logit.backward()
    gxi = (xt.grad * xt).detach().cpu().numpy()[0]

    label_txt, _ = risk_badge(prob)
    print("\n================ PREDICTION RESULT ================")
    print(f"Variant      : {gene} : p.{ref_aa}{pos}{alt_aa} (NT: {ref_nt}->{alt_nt})")
    print(f"Probability  : {prob * 100:.2f}%")
    print(f"Assessment   : {label_txt}")
    print(f"Grantham Dist: {bdict['grantham_dist']:.1f}")
    print("Top 5 Local Biochemical Attributions (Grad x Input):")
    order = np.argsort(np.abs(gxi))[::-1]
    for j in order[:5]:
        print(f"  {biochem_cols[j]:18s} | val={raw_vec[0, j]:7.2f} | attr={gxi[j]:+.4f}")
    print("===================================================")

    if not args.no_html:
        print("[4/4] Generating HTML report...")
        left, right = get_41_window(seq, pos)
        top_attrs = [(biochem_cols[j], float(raw_vec[0, j]), float(gxi[j])) for j in order[:10]]
        safe_id = f"CLI_{gene}_p.{ref_aa}{pos}{alt_aa}"
        item = {
            "id": safe_id,
            "title": f"{gene} : p.{ref_aa}{pos}{alt_aa}",
            "subtitle": f"CLI Prediction | NT: {ref_nt} → {alt_nt} | Swiss-Prot len={len(seq)} aa",
            "category": "CLI User Input",
            "true_label": -1,
            "prob": prob,
            "grantham": bdict["grantham_dist"],
            "seq_left": left,
            "seq_right": right,
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "top_attrs": top_attrs,
            "max_attr": max(abs(a[2]) for a in top_attrs),
        }
        generate_html_reports([item], out_dir=args.out_dir)
        print(f"Saved HTML report: {os.path.join(args.out_dir, safe_id + '.html')}")

if __name__ == "__main__":
    main()
