
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# FRESHTRACK2 - DATASET INSPECTION
# ==========================================

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"

REPORT_PATH = PROJECT_ROOT / "reports"

REPORT_PATH.mkdir(parents=True, exist_ok=True)

# 2. Load the dataset
print("\n========== FRESHTRACK2 DATASET INSPECTION ==========\n")

df = pd.read_excel(DATA_PATH)

# 3. Dataset dimensions
print("1. DATASET DIMENSIONS")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# 4. Column names
print("\n2. COLUMN NAMES")
for column in df.columns:
    print("-", column)

# 5. Data types
print("\n3. DATA TYPES")
print(df.dtypes)

# 6. Missing values
print("\n4. MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0])

# 7. Duplicate records
print("\n5. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# 8. Descriptive statistics
print("\n6. DESCRIPTIVE STATISTICS")
print(df.describe().round(2).to_string())

# 9. Constant columns
print("\n7. CONSTANT COLUMNS")
constant_columns = [
    column for column in df.columns
    if df[column].nunique(dropna=False) <= 1
]
print(constant_columns)

# 10. Save reports
df.describe().round(2).to_csv(
    REPORT_PATH / "descriptive_statistics.csv"
)

df.isnull().sum().to_csv(
    REPORT_PATH / "missing_values.csv"
)

pd.DataFrame({
    "Column": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique(dropna=False).values
}).to_csv(
    REPORT_PATH / "dataset_profile.csv",
    index=False
)

print("\n8. REPORTS SAVED")
print("Location:", REPORT_PATH)

print("\n========== INSPECTION COMPLETED ==========\n")
