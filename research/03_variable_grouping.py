
from pathlib import Path
import pandas as pd

# ==========================================
# FRESHTRACK2 - VARIABLE CLASSIFICATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"
OUTPUT_PATH = PROJECT_ROOT / "research" / "variable_groups.csv"

df = pd.read_excel(DATA_PATH)

def classify_variable(column):

    if column in ["Nores", "Wilayah"]:
        return "Household Identification"

    elif column in [
        "JART", "Usia_suami", "Pddkn_suami",
        "Usia_istri", "Pddkn_istri"
    ]:
        return "Demographics"

    elif column in [
        "pdpt_perkap",
        "Penglu_pangan_perkap",
        "Penglu_nonpangan_perkap",
        "Penglu_total_perkap"
    ]:
        return "Economic Characteristics"

    elif column.startswith("AV_"):
        return "AV Measurements"

    elif column.startswith("NAV_"):
        return "NAV Measurements"

    elif column.startswith("Total_"):
        return "Total Measurements"

    return "Needs Review"


# Create classification table
result = pd.DataFrame({
    "Variable_Name": df.columns,
    "Variable_Group": [
        classify_variable(col) for col in df.columns
    ],
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values
})

# Save results
result.to_csv(OUTPUT_PATH, index=False)

# Display group counts
print("\n========== VARIABLE CLASSIFICATION ==========\n")

print(result.groupby("Variable_Group").size())

print("\nVARIABLE DETAILS\n")
print(result.to_string(index=False))

print("\nSaved to:", OUTPUT_PATH)
print("\n=============================================")
