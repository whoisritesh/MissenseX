import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

INPUT_PATH = "data/processed/missense_with_protein_seq.parquet"
OUT_WT = "data/processed/esm2_3b_wt_mutsite.npy"
OUT_DELTA = "data/processed/esm2_3b_delta_mutsite.npy"
MODEL_NAME = "facebook/esm2_t36_3B_UR50D"
BATCH_SIZE = 128  # Safe and fast on 100GB VRAM with bf16 & seq len 41

def clean_seq(seq):
    # Replace padding '-' with 'X' (unknown) or strip padding carefully
    # Here we keep exact length 41 so the mutation stays at index 20 (token 21)
    return seq.replace("-", "X")

@torch.no_grad()
def extract_batch_embeddings(seqs, tokenizer, model, device):
    inputs = tokenizer(
        seqs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64,
        add_special_tokens=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)
    # Token 0 is <cls>, residue 0..40 are tokens 1..41 -> mutation site (pos 20) is token 21
    hidden = outputs.last_hidden_state  # (B, L, 2560)
    mut_emb = hidden[:, 21, :].to(torch.float16).cpu().numpy()
    return mut_emb

def main():
    os.makedirs("data/processed", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_NAME} on {device} (bfloat16)...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s.")

    df = pd.read_parquet(INPUT_PATH)
    wt_seqs = [clean_seq(s) for s in df["WT_Window_41"].values]
    mt_seqs = [clean_seq(s) for s in df["MT_Window_41"].values]
    n = len(wt_seqs)
    print(f"Extracting embeddings for {n:,} variants (batch_size={BATCH_SIZE})...")

    wt_list = []
    delta_list = []
    t_start = time.time()

    for i in range(0, n, BATCH_SIZE):
        wt_b = extract_batch_embeddings(wt_seqs[i:i+BATCH_SIZE], tokenizer, model, device)
        mt_b = extract_batch_embeddings(mt_seqs[i:i+BATCH_SIZE], tokenizer, model, device)
        wt_list.append(wt_b)
        delta_list.append((mt_b - wt_b).astype(np.float16))

        if (i // BATCH_SIZE) % 50 == 0 or (i + BATCH_SIZE) >= n:
            done = min(i + BATCH_SIZE, n)
            elapsed = time.time() - t_start
            print(f"  Processed {done:,}/{n:,} ({done/n*100:.1f}%) in {elapsed:.1f}s")

    wt_arr = np.concatenate(wt_list, axis=0)
    delta_arr = np.concatenate(delta_list, axis=0)

    np.save(OUT_WT, wt_arr)
    np.save(OUT_DELTA, delta_arr)
    print(f"\nSaved WT embeddings:    {OUT_WT} {wt_arr.shape} ({wt_arr.nbytes/1e6:.1f} MB)")
    print(f"Saved Delta embeddings: {OUT_DELTA} {delta_arr.shape} ({delta_arr.nbytes/1e6:.1f} MB)")

if __name__ == "__main__":
    main()
