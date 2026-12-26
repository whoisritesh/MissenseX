import math
import pandas as pd
import numpy as np

INPUT_PATH = "data/processed/clinvar_grch38_missense_clean.tsv"
OUTPUT_PATH = "data/processed/missense_features_physicochem.parquet"

# Biochemical property scales for standard 20 amino acids
HYDROPHOBICITY = {  # Kyte-Doolittle
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

MOL_WEIGHT = {  # Daltons
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2,
    "Q": 146.2, "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2,
    "L": 131.2, "K": 146.2, "M": 149.2, "F": 165.2, "P": 115.1,
    "S": 105.1, "T": 119.1, "W": 204.2, "Y": 181.2, "V": 117.1,
}

CHARGE = {  # Net charge at physiological pH (~7.4)
    "A": 0.0, "R": 1.0, "N": 0.0, "D": -1.0, "C": 0.0,
    "Q": 0.0, "E": -1.0, "G": 0.0, "H": 0.1, "I": 0.0,
    "L": 0.0, "K": 1.0, "M": 0.0, "F": 0.0, "P": 0.0,
    "S": 0.0, "T": 0.0, "W": 0.0, "Y": 0.0, "V": 0.0,
}

VOLUME = {  # Grantham volume
    "A": 31, "R": 124, "N": 56, "D": 54, "C": 55,
    "Q": 85, "E": 83, "G": 3, "H": 96, "I": 111,
    "L": 111, "K": 119, "M": 105, "F": 132, "P": 32.5,
    "S": 32, "T": 61, "W": 170, "Y": 136, "V": 84,
}

POLARITY = {  # Grantham polarity
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5,
    "Q": 10.5, "E": 12.3, "G": 9.0, "H": 10.4, "I": 5.2,
    "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2, "P": 8.0,
    "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}

COMPOSITION = {  # Grantham composition
    "A": 0.0, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75,
    "Q": 0.89, "E": 0.92, "G": 0.74, "H": 0.58, "I": 0.0,
    "L": 0.0, "K": 0.33, "M": 0.0, "F": 0.0, "P": 0.39,
    "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.0,
}

PURINES = {"A", "G"}
GC_BASES = {"G", "C"}

def add_scale(df, name, scale):
    ref_val = df["RefAA"].map(scale)
    alt_val = df["AltAA"].map(scale)
    df[f"{name}_ref"] = ref_val
    df[f"{name}_alt"] = alt_val
    df[f"{name}_delta"] = alt_val - ref_val
    df[f"{name}_abs_delta"] = (alt_val - ref_val).abs()

def main():
    df = pd.read_csv(INPUT_PATH, sep="\t", low_memory=False)
    print(f"Loaded missense variants: {len(df):,}")

    # 1. Physicochemical property features
    add_scale(df, "hydro", HYDROPHOBICITY)
    add_scale(df, "mw", MOL_WEIGHT)
    add_scale(df, "charge", CHARGE)
    add_scale(df, "vol", VOLUME)
    add_scale(df, "pol", POLARITY)
    add_scale(df, "comp", COMPOSITION)

    # 2. Grantham distance (standard chemical dissimilarity metric)
    dc = df["comp_delta"]
    dp = df["pol_delta"]
    dv = df["vol_delta"]
    df["grantham_dist"] = 50.723 * np.sqrt(1.833 * (dc ** 2) + 0.1018 * (dp ** 2) + 0.000399 * (dv ** 2))

    # 3. Structural disruption indicator flags
    df["to_proline"] = (df["AltAA"] == "P").astype(int)
    df["from_proline"] = (df["RefAA"] == "P").astype(int)
    df["to_glycine"] = (df["AltAA"] == "G").astype(int)
    df["from_glycine"] = (df["RefAA"] == "G").astype(int)
    df["from_cysteine"] = (df["RefAA"] == "C").astype(int)
    df["to_cysteine"] = (df["AltAA"] == "C").astype(int)
    df["charge_flip"] = (df["charge_ref"] * df["charge_alt"] < 0).astype(int)

    # 4. DNA-level substitution features
    df["is_transition"] = (
        df["ReferenceAlleleVCF"].isin(PURINES) == df["AlternateAlleleVCF"].isin(PURINES)
    ).astype(int)
    df["ref_is_gc"] = df["ReferenceAlleleVCF"].isin(GC_BASES).astype(int)
    df["alt_is_gc"] = df["AlternateAlleleVCF"].isin(GC_BASES).astype(int)
    df["delta_gc"] = df["alt_is_gc"] - df["ref_is_gc"]

    # 5. Quick sanity check: no NaNs in engineered features
    feature_cols = [c for c in df.columns if any(c.startswith(p) for p in [
        "hydro_", "mw_", "charge_", "vol_", "pol_", "comp_", "grantham",
        "to_", "from_", "is_transition", "ref_is_gc", "alt_is_gc", "delta_gc"
    ])]
    missing = df[feature_cols].isna().sum().sum()
    print(f"Engineered {len(feature_cols)} biochemical/DNA features. Missing values: {missing}")

    # Quick biological sanity check: mean Grantham distance by class
    print("\n--- Biological Sanity Check (Mean Grantham Distance) ---")
    print(df.groupby("Label")["grantham_dist"].mean().rename({0: "Benign/LB (0)", 1: "Pathogenic/LP (1)"}))

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved feature dataset to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
