import re
import pandas as pd

INPUT_PATH = "data/processed/clinvar_grch38_snv_highconf.tsv"
OUTPUT_ALL_CLEAN = "data/processed/clinvar_grch38_snv_clean.tsv"
OUTPUT_MISSENSE = "data/processed/clinvar_grch38_missense_clean.tsv"

AA3_TO_AA1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
VALID_BASES = {"A", "C", "G", "T"}

def parse_missense(name):
    if not isinstance(name, str):
        return None, None, None
    match = MISSENSE_RE.search(name)
    if not match:
        return None, None, None
    ref3, pos, alt3 = match.groups()
    if ref3 in AA3_TO_AA1 and alt3 in AA3_TO_AA1 and ref3 != alt3:
        return AA3_TO_AA1[ref3], int(pos), AA3_TO_AA1[alt3]
    return None, None, None

def main():
    df = pd.read_csv(INPUT_PATH, sep="\t", low_memory=False)
    if "#AlleleID" in df.columns:
        df = df.rename(columns={"#AlleleID": "AlleleID"})
    print(f"Loaded high-conf SNVs: {len(df):,}")

    # 1. Validate ref/alt alleles (single standard DNA base, ref != alt)
    df["ReferenceAlleleVCF"] = df["ReferenceAlleleVCF"].astype(str).str.upper().str.strip()
    df["AlternateAlleleVCF"] = df["AlternateAlleleVCF"].astype(str).str.upper().str.strip()
    valid_allele = (
        df["ReferenceAlleleVCF"].isin(VALID_BASES)
        & df["AlternateAlleleVCF"].isin(VALID_BASES)
        & (df["ReferenceAlleleVCF"] != df["AlternateAlleleVCF"])
    )
    df = df[valid_allele].copy()
    print(f"After valid A/C/G/T allele filter: {len(df):,}")

    # 2. Drop duplicate genomic variants (same Chr, Start, Ref, Alt)
    # Keep the entry with highest certainty/most recent evaluation date
    df["EvalDate"] = pd.to_datetime(df["LastEvaluated"], errors="coerce")
    df = df.sort_values("EvalDate", ascending=False)
    df = df.drop_duplicates(subset=["Chromosome", "Start", "ReferenceAlleleVCF", "AlternateAlleleVCF"], keep="first")
    print(f"After deduplication on (Chr, Pos, Ref, Alt): {len(df):,}")

    # 3. Extract transcript ID (e.g., NM_007294.4)
    df["Transcript"] = df["Name"].astype(str).str.extract(r"(NM_\d+\.\d+)")

    # Save cleaned all-SNV dataset
    df.to_csv(OUTPUT_ALL_CLEAN, sep="\t", index=False)

    # 4. Extract missense variants
    parsed = df["Name"].apply(parse_missense)
    df["RefAA"] = [p[0] for p in parsed]
    df["AA_Pos"] = [p[1] for p in parsed]
    df["AltAA"] = [p[2] for p in parsed]

    missense_df = df[df["RefAA"].notna() & df["AltAA"].notna()].copy()
    missense_df["AA_Pos"] = missense_df["AA_Pos"].astype(int)
    missense_df["EvalYear"] = missense_df["EvalDate"].dt.year

    print(f"\n--- Missense Cohort Summary ---")
    print(f"Total clean missense SNVs: {len(missense_df):,}")
    print(missense_df["Label"].value_counts().rename({1: "Pathogenic/LP (1)", 0: "Benign/LB (0)"}))
    print(f"\nUnique genes (missense): {missense_df['GeneSymbol'].nunique():,}")
    mixed_genes = (missense_df.groupby("GeneSymbol")["Label"].nunique() == 2).sum()
    print(f"Mixed genes (both P/LP and B/LB missense): {mixed_genes:,}")

    print("\n--- Evaluation Year Distribution (Top Recent Years) ---")
    print(missense_df["EvalYear"].value_counts().sort_index().tail(8))

    missense_df.to_csv(OUTPUT_MISSENSE, sep="\t", index=False)
    print(f"\nSaved clean missense dataset to: {OUTPUT_MISSENSE}")

if __name__ == "__main__":
    main()
