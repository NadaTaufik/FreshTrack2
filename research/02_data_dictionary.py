
from pathlib import Path
import pandas as pd

# ==========================================
# FRESHTRACK2 - DATA DICTIONARY GENERATOR
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"

OUTPUT_PATH = PROJECT_ROOT / "research" / "data_dictionary_template.csv"

# Load original dataset
df = pd.read_excel(DATA_PATH)

# Build data dictionary template
dictionary = pd.DataFrame({
    "Variable_Name": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique(dropna=False).values,
    "Sample_Values": [
        ", ".join(map(str, df[col].dropna().unique()[:5]))
        for col in df.columns
    ],
    "Description": "",
    "Measurement_Unit": "",
    "Variable_Category": "",
    "ML_Role": "",
    "Notes": ""
})

# Save the template
dictionary.to_csv(OUTPUT_PATH, index=False)

print("\n========== FRESHTRACK2 DATA DICTIONARY ==========")

print("Total variables:", len(dictionary))

print("\nVARIABLE INVENTORY")

for index, column in enumerate(df.columns, start=1):
    print(f"{index:02d}. {column}")

print("\nDATA DICTIONARY TEMPLATE CREATED")
print("Saved at:", OUTPUT_PATH)

print("\n=================================================")
