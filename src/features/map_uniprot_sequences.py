import gzip
import pandas as pd

MISSENSE_PATH = "data/processed/missense_features_physicochem.parquet"
UNIPROT_FASTA = "data/raw/uniprot_human_reviewed.fasta.gz"
OUTPUT_PATH = "data/processed/missense_with_protein_seq.parquet"

def load_uniprot_by_gene(fasta_path):
    """Maps GeneSymbol -> longest reviewed canonical sequence."""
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
                # Parse GN=GENE from UniProt header
                gene = None
                for token in line.split():
                    if token.startswith("GN="):
                        gene = token.split("=", 1)[1]
                        break
            else:
                seq_chunks.append(line)
        commit()
    return gene_to_seq

def main():
    print("Loading reviewed human UniProt sequences...")
    gene_to_seq = load_uniprot_by_gene(UNIPROT_FASTA)
    print(f"Loaded {len(gene_to_seq):,} unique human genes from Swiss-Prot.")

    df = pd.read_parquet(MISSENSE_PATH)
    df["ProtSeq"] = df["GeneSymbol"].map(gene_to_seq)
    has_seq = df["ProtSeq"].notna()
    print(f"Variants matched to a UniProt gene symbol: {has_seq.sum():,} / {len(df):,} ({has_seq.mean()*100:.1f}%)")

    # Verify RefAA matches exact amino acid at AA_Pos (1-indexed)
    def verify_ref(row):
        seq = row["ProtSeq"]
        pos = int(row["AA_Pos"])
        if not isinstance(seq, str) or pos < 1 or pos > len(seq):
            return False
        return seq[pos - 1] == row["RefAA"]

    matched_df = df[has_seq].copy()
    matched_df["RefMatch"] = matched_df.apply(verify_ref, axis=1)
    print(f"Exact RefAA position match rate: {matched_df['RefMatch'].sum():,} / {len(matched_df):,} ({matched_df['RefMatch'].mean()*100:.1f}%)")

    clean_df = matched_df[matched_df["RefMatch"]].copy()

    # Extract local protein sequence window (flanking +-20 amino acids, 41 aa total)
    WINDOW = 20
    def extract_window(row, alt=False):
        seq = row["ProtSeq"]
        pos = int(row["AA_Pos"]) - 1
        start = max(0, pos - WINDOW)
        end = min(len(seq), pos + WINDOW + 1)
        left_pad = "-" * max(0, WINDOW - pos)
        right_pad = "-" * max(0, (pos + WINDOW + 1) - len(seq))
        aa = row["AltAA"] if alt else seq[pos]
        return left_pad + seq[start:pos] + aa + seq[pos+1:end] + right_pad

    clean_df["WT_Window_41"] = clean_df.apply(lambda r: extract_window(r, alt=False), axis=1)
    clean_df["MT_Window_41"] = clean_df.apply(lambda r: extract_window(r, alt=True), axis=1)
    clean_df = clean_df.drop(columns=["ProtSeq", "RefMatch"])

    print(f"\nSaved {len(clean_df):,} verified variants with 41-aa WT/MT windows to: {OUTPUT_PATH}")
    clean_df.to_parquet(OUTPUT_PATH, index=False)

if __name__ == "__main__":
    main()
