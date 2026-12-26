
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "food_waste_cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("CLEANED DATASET REPORT")
print("=" * 40)

print("Dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nDuplicate rows:", df.duplicated().sum())

print("\nColumn names:")
for column in df.columns:
    print("-", column)

print("\nTarget variable statistics:")
target = "Total_FW_perkap_thn_bobot_ART"
print(df[target].describe())

print("\nFirst five rows:")
print(df.head())
