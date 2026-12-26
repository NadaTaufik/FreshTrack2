
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "food_waste_cleaned.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"

df = pd.read_csv(INPUT_PATH)

# Household characteristics and economic features
features = [
    "Wilayah",
    "JART",
    "Usia_suami",
    "Pddkn_suami",
    "Usia_istri",
    "Pddkn_istri",
    "pdpt_perkap",
    "Penglu_pangan_perkap",
    "Penglu_nonpangan_perkap"
]

target = "Total_FW_perkap_thn_bobot_ART"

# Keep the household ID for identification, not model training
model_df = df[["Nores"] + features + [target]].copy()

model_df.to_csv(OUTPUT_PATH, index=False)

print("MODELING DATASET CREATED")
print("=" * 40)
print("Shape:", model_df.shape)
print("\nFeatures:")
for feature in features:
    print("-", feature)

print("\nTarget:", target)
print("\nMissing values:")
print(model_df.isnull().sum()[model_df.isnull().sum() > 0])

print("\nFirst five rows:")
print(model_df.head())

print("\nSaved to:", OUTPUT_PATH)
