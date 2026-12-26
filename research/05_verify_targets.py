
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# FRESHTRACK2 - TARGET VERIFICATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"

df = pd.read_excel(DATA_PATH)

target_1 = "Total_FW_perkap_thn_bobot_ART"
target_2 = "FW_Kg_perkap_thn_bobot_ART"

print("\n========== TARGET VERIFICATION ==========\n")

# 1. Check whether both columns exist
print("1. TARGET COLUMN CHECK")

print(target_1, ":", target_1 in df.columns)
print(target_2, ":", target_2 in df.columns)

# 2. Compare values
print("\n2. TARGET COMPARISON")

if target_1 in df.columns and target_2 in df.columns:

    print(
        "Exactly identical:",
        df[target_1].equals(df[target_2])
    )

    print(
        "Maximum absolute difference:",
        np.nanmax(
            np.abs(
                df[target_1] - df[target_2]
            )
        )
    )

    print(
        "Correlation:",
        df[[target_1, target_2]].corr().iloc[0, 1]
    )

# 3. Descriptive statistics
print("\n3. TARGET STATISTICS")

print(
    df[[target_1, target_2]]
    .describe()
    .round(2)
)

# 4. Check target distribution
print("\n4. TARGET DISTRIBUTION")

print(
    df[target_1]
    .describe(percentiles=[0.25, 0.50, 0.75])
    .round(2)
)

print("\n========== VERIFICATION COMPLETE ==========\n")
