
from pathlib import Path
import pandas as pd

# ==========================================
# FRESHTRACK2 - FEATURE SELECTION MATRIX
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"
OUTPUT_PATH = ROOT / "research" / "feature_selection_matrix.csv"

df = pd.read_excel(DATA_PATH)

TARGET = "Total_FW_perkap_thn_bobot_ART"

DUPLICATE_TARGET = "FW_Kg_perkap_thn_bobot_ART"

CONSTANT_COLUMNS = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]

HOUSEHOLD_FEATURES = [
    "Wilayah",
    "JART",
    "Usia_suami",
    "Pddkn_suami",
    "Usia_istri",
    "Pddkn_istri",
    "pdpt_perkap",
    "Penglu_pangan_perkap",
    "Penglu_nonpangan_perkap",
    "Penglu_total_perkap"
]

rows = []

for col in df.columns:

    if col == "Nores":
        role = "Identifier"
        regression = "No"
        classification = "No"
        clustering = "No"
        reason = "Household identifier, not a predictive feature"

    elif col == TARGET:
        role = "Regression Target / Classification Source"
        regression = "Target (y)"
        classification = "Source for class labels"
        clustering = "No"
        reason = "Official annual food waste target"

    elif col == DUPLICATE_TARGET:
        role = "Duplicate Target"
        regression = "No"
        classification = "No"
        clustering = "No"
        reason = "Exactly identical to official target"

    elif col in CONSTANT_COLUMNS:
        role = "Constant Variable"
        regression = "No"
        classification = "No"
        clustering = "No"
        reason = "No variation across observations"

    elif col in HOUSEHOLD_FEATURES:
        role = "Household Characteristic"
        regression = "Candidate X"
        classification = "Candidate X"
        clustering = "Candidate X"
        reason = "Potential household explanatory variable"

    elif col.startswith(("AV_", "NAV_", "Total_")):
        role = "Food Waste Measurement"
        regression = "Exclude initially"
        classification = "Exclude initially"
        clustering = "Review"
        reason = "Potential direct target component or redundant aggregate"

    else:
        role = "Needs Review"
        regression = "Review"
        classification = "Review"
        clustering = "Review"
        reason = "Meaning and relevance need verification"

    rows.append({
        "Variable": col,
        "Role": role,
        "Regression": regression,
        "Classification": classification,
        "Clustering": clustering,
        "Reason": reason
    })

matrix = pd.DataFrame(rows)

matrix.to_csv(OUTPUT_PATH, index=False)

print("\n========== FEATURE SELECTION MATRIX ==========\n")

print("Total variables:", len(matrix))

print("\nVARIABLE ROLE COUNTS")
print(matrix["Role"].value_counts())

print("\nSUPERVISED LEARNING CANDIDATES")
print(
    matrix[matrix["Regression"] == "Candidate X"]["Variable"]
    .to_list()
)

print("\nFEATURE SELECTION MATRIX SAVED")
print(OUTPUT_PATH)

print("\n==============================================")
