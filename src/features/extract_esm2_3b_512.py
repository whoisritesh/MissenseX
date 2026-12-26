import os
import gzip
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

MISSENSE_PATH = "data/processed/missense_with_protein_seq.parquet"
UNIPROT_FASTA = "data/raw/uniprot_human_reviewed.fasta.gz"
OUT_WT = "data/processed/esm2_3b_512_wt_mutsite.npy"
OUT_DELTA = "data/processed/esm2_3b_512_delta_mutsite.npy"
MODEL_NAME = "facebook/esm2_t36_3B_UR50D"

WIN_LEN = 512
BATCH_SIZE = 16  # Safe for 512-aa x 3B model on 100GB VRAM with bf16

def load_uniprot_by_gene(fasta_path):
    gene_to_seq = {}
    gene = None
    seq_chunks = []
    def commit():
        if gene and seq_chunks:
            seq = "".join(seq_chunks)
            if gene not in gene_to_seq or len(seq) > len(gene_to_seq[gene]):
                gene_to_seq[gene] = seq
    with gzip.open(fasta_path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                commit()
                seq_chunks = []
                gene = None
                for token in line.split():
                    if token.startswith("GN="):
                        gene = token.split("=", 1)[1]
                        break
            else:
                seq_chunks.append(line)
        commit()
    return gene_to_seq

def crop_window(seq, pos_1idx, alt_aa=None, win_len=WIN_LEN):
    """Returns (cropped_seq, mut_idx_0based_in_crop)."""
    pos = int(pos_1idx) - 1
    L = len(seq)
    if L <= win_len:
        start = 0
        end = L
    else:
        half = win_len // 2
        start = max(0, pos - half)
        end = start + win_len
        if end > L:
            end = L
            start = max(0, L - win_len)
    sub = list(seq[start:end])
    mut_idx = pos - start
    if alt_aa is not None:
        sub[mut_idx] = alt_aa
    return "".join(sub), mut_idx

@torch.no_grad()
def extract_batch(seqs, mut_idxs, tokenizer, model, device):
    inputs = tokenizer(
        seqs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=WIN_LEN + 2,
        add_special_tokens=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    hidden = model(**inputs).last_hidden_state  # (B, L, 2560)
    # Token 0 is <cls>, so residue mut_idx is at token mut_idx + 1
    batch_indices = torch.arange(len(seqs), device=device)
    token_indices = torch.tensor([m + 1 for m in mut_idxs], device=device)
    mut_emb = hidden[batch_indices, token_indices, :].to(torch.float16).cpu().numpy()
    return mut_emb

def main():
    os.makedirs("data/processed", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading UniProt sequences and variant table...")
    gene_to_seq = load_uniprot_by_gene(UNIPROT_FASTA)
    df = pd.read_parquet(MISSENSE_PATH)

    wt_seqs, mt_seqs, mut_idxs = [], [], []
    for gene, pos, alt in zip(df["GeneSymbol"].values, df["AA_Pos"].values, df["AltAA"].values):
        seq = gene_to_seq[gene]
        w_seq, m_idx = crop_window(seq, pos, alt_aa=None)
        m_seq, _ = crop_window(seq, pos, alt_aa=alt)
        wt_seqs.append(w_seq)
        mt_seqs.append(m_seq)
        mut_idxs.append(m_idx)

    n = len(wt_seqs)
    print(f"Prepared {n:,} pairs of {WIN_LEN}-aa WT/MT windows.")

    print(f"Loading {MODEL_NAME} on {device} (bfloat16)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(device)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s.")

    wt_list, delta_list = [], []
    t_start = time.time()
    for i in range(0, n, BATCH_SIZE):
        wt_b = extract_batch(wt_seqs[i:i+BATCH_SIZE], mut_idxs[i:i+BATCH_SIZE], tokenizer, model, device)
        mt_b = extract_batch(mt_seqs[i:i+BATCH_SIZE], mut_idxs[i:i+BATCH_SIZE], tokenizer, model, device)
        wt_list.append(wt_b)
        delta_list.append((mt_b - wt_b).astype(np.float16))

        if (i // BATCH_SIZE) % 200 == 0 or (i + BATCH_SIZE) >= n:
            done = min(i + BATCH_SIZE, n)
            elapsed = time.time() - t_start
            print(f"  Processed {done:,}/{n:,} ({done/n*100:.1f}%) in {elapsed:.1f}s")

    wt_arr = np.concatenate(wt_list, axis=0)
    delta_arr = np.concatenate(delta_list, axis=0)
    np.save(OUT_WT, wt_arr)
    np.save(OUT_DELTA, delta_arr)
    print(f"\nSaved 512-aa WT embeddings:    {OUT_WT} {wt_arr.shape}")
    print(f"Saved 512-aa Delta embeddings: {OUT_DELTA} {delta_arr.shape}")

if __name__ == "__main__":
    main()
