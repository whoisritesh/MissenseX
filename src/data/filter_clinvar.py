import pandas as pd

INPUT_PATH = "data/raw/variant_summary.txt.gz"
OUTPUT_PATH = "data/processed/clinvar_grch38_snv_highconf.tsv"

HIGH_CONF_STATUS = {
    "criteria provided, multiple submitters, no conflicts",
    "reviewed by expert panel",
    "practice guideline",
}

def load_and_filter_clinvar():
    print("Loading ClinVar variant_summary (this may take 30-60 seconds)...")
    cols = [
        "#AlleleID", "Type", "Name", "GeneID", "GeneSymbol",
        "ClinicalSignificance", "LastEvaluated", "ReviewStatus",
        "Assembly", "Chromosome", "Start", "Stop",
        "ReferenceAlleleVCF", "AlternateAlleleVCF", "RS# (dbSNP)"
    ]
    df = pd.read_csv(INPUT_PATH, sep="\t", usecols=cols, low_memory=False)
    print(f"Total raw records: {len(df):,}")

    # 1. Keep GRCh38 only
    df = df[df["Assembly"] == "GRCh38"]
    print(f"After GRCh38 filter: {len(df):,}")

    # 2. Keep Single Nucleotide Variants (SNVs) on standard chromosomes
    valid_chroms = [str(i) for i in range(1, 23)] + ["X", "Y"]
    df = df[(df["Type"] == "single nucleotide variant") & (df["Chromosome"].astype(str).isin(valid_chroms))]
    print(f"After SNV & canonical chromosome filter: {len(df):,}")

    # 3. Keep high-confidence review status (>= 2 stars)
    df = df[df["ReviewStatus"].isin(HIGH_CONF_STATUS)]
    print(f"After >=2 star review status filter: {len(df):,}")

    # 4. Define clean binary target labels
    path_labels = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
    benign_labels = {"Benign", "Likely benign", "Benign/Likely benign"}

    def map_label(sig):
        if sig in path_labels:
            return 1
        elif sig in benign_labels:
            return 0
        return -1

    df["Label"] = df["ClinicalSignificance"].apply(map_label)
    df = df[df["Label"].isin([0, 1])]
    print(f"After binary P/LP vs B/LB filter: {len(df):,}")

    # 5. Summary stats
    print("\n--- Class Distribution ---")
    print(df["Label"].value_counts().rename({1: "Pathogenic/LP (1)", 0: "Benign/LB (0)"}))
    print(f"\nUnique genes: {df['GeneSymbol'].nunique():,}")

    # Check how many genes have BOTH pathogenic and benign variants (crucial for Gap 1!)
    gene_classes = df.groupby("GeneSymbol")["Label"].nunique()
    mixed_genes = (gene_classes == 2).sum()
    print(f"Mixed genes (contain both P/LP and B/LB): {mixed_genes:,}")

    df.to_csv(OUTPUT_PATH, sep="\t", index=False)
    print(f"\nSaved filtered dataset to: {OUTPUT_PATH}")

if __name__ == "__main__":
    load_and_filter_clinvar()
