
from pathlib import Path
import pandas as pd

# ==========================================
# FRESHTRACK2 - INITIAL DATA CLEANING
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"
OUTPUT_PATH = ROOT / "data" / "processed" / "food_waste_cleaned.csv"

df = pd.read_excel(DATA_PATH)

print("\n========== INITIAL DATA CLEANING ==========\n")

# 1. Preserve original data
cleaned = df.copy()

# 2. Remove duplicate records
before = len(cleaned)
cleaned = cleaned.drop_duplicates()
print("Duplicate records removed:", before - len(cleaned))

# 3. Remove identifier from predictive dataset
# Keep it in a separate column for traceability
household_ids = cleaned["Nores"].copy()
cleaned = cleaned.drop(columns=["Nores"])

# 4. Remove duplicate target column
cleaned = cleaned.drop(
    columns=["FW_Kg_perkap_thn_bobot_ART"]
)

# 5. Remove constant columns
constant_columns = [
    col for col in cleaned.columns
    if cleaned[col].nunique(dropna=False) <= 1
]

cleaned = cleaned.drop(columns=constant_columns)

print("Constant columns removed:", constant_columns)

# 6. Report missing values
print("\nMissing values:")
print(cleaned.isnull().sum()[cleaned.isnull().sum() > 0])

# 7. Save cleaned structural dataset
cleaned.insert(0, "Nores", household_ids.values)

cleaned.to_csv(OUTPUT_PATH, index=False)

print("\nOriginal shape:", df.shape)
print("Processed shape:", cleaned.shape)
print("Saved:", OUTPUT_PATH)

print("\n========== CLEANING COMPLETED ==========\n")
