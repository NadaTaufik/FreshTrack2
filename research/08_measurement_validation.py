
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# FRESHTRACK2 - MEASUREMENT VALIDATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

df = pd.read_excel(DATA_PATH)

print("\n========== MEASUREMENT VALIDATION ==========\n")

# 1. Check target duplication
target_1 = "Total_FW_perkap_thn_bobot_ART"
target_2 = "FW_Kg_perkap_thn_bobot_ART"

print("1. TARGET DUPLICATION")
print("Identical:", df[target_1].equals(df[target_2]))

# 2. Check AV + NAV = Total
av = "AV_perkap_thn_bobot_ART"
nav = "NAV_perkap_thn_bobot_ART"
total = "Total_FW_perkap_thn_bobot_ART"

calculated_total = df[av] + df[nav]

difference = (calculated_total - df[total]).abs()

print("\n2. ANNUAL FOOD WASTE CONSISTENCY")
print("Mean absolute difference:", difference.mean())
print("Maximum difference:", difference.max())
print(
    "Matching within rounding tolerance:",
    np.isclose(calculated_total, df[total], atol=0.11).sum(),
    "out of", len(df)
)

# 3. Check AV + NAV kilogram measurements
av_kg = "AV_Kg_perkap_bobot_ART"
nav_kg = "NAV_Kg_perkap_thn_bobot_ART"
fw_kg = "FW_Kg_perkap_thn_bobot_ART"

kg_difference = (
    df[av_kg] + df[nav_kg] - df[fw_kg]
).abs()

print("\n3. KILOGRAM MEASUREMENT CONSISTENCY")
print("Mean absolute difference:", kg_difference.mean())
print("Maximum difference:", kg_difference.max())

# 4. Check repeated food-waste profiles
waste_columns = [
    c for c in df.columns
    if c.startswith(("AV_", "NAV_", "Total_"))
]

repeated_profiles = df.duplicated(
    subset=waste_columns,
    keep=False
)

print("\n4. REPEATED FOOD-WASTE PROFILES")
print("Rows sharing a repeated profile:", repeated_profiles.sum())

# 5. Save validation report
report = pd.DataFrame({
    "Row_Number": range(1, len(df) + 1),
    "Official_Total": df[total],
    "Calculated_AV_plus_NAV": calculated_total,
    "Absolute_Difference": difference,
    "Matches_Within_Tolerance": np.isclose(
        calculated_total, df[total], atol=0.11
    )
})

report.to_csv(
    REPORT_PATH / "measurement_validation.csv",
    index=False
)

print("\n5. REPORT SAVED")
print(REPORT_PATH / "measurement_validation.csv")

print("\n========== VALIDATION COMPLETED ==========\n")
