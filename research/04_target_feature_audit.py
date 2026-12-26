
from pathlib import Path
import pandas as pd

# ==========================================
# FRESHTRACK2 - TARGET AND FEATURE AUDIT
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"
OUTPUT_PATH = ROOT / "research" / "target_feature_audit.csv"

df = pd.read_excel(DATA_PATH)

print("\n========== TARGET AND FEATURE AUDIT ==========\n")

# 1. Identify possible food waste target columns
target_candidates = [
    col for col in df.columns
    if "FW" in col.upper()
]

print("1. POSSIBLE FOOD WASTE TARGETS")
for col in target_candidates:
    print(f"{col}: {df[col].nunique()} unique values")

# 2. Identify food waste measurement groups
groups = {
    "AV": [c for c in df.columns if c.startswith("AV_")],
    "NAV": [c for c in df.columns if c.startswith("NAV_")],
    "TOTAL": [c for c in df.columns if c.startswith("Total_")]
}

print("\n2. FOOD WASTE MEASUREMENT GROUPS")
for group, columns in groups.items():
    print(f"\n{group}: {len(columns)} columns")
    for col in columns:
        print(" -", col)

# 3. Identify household characteristics
characteristics = [
    c for c in df.columns
    if not c.startswith(("AV_", "NAV_", "Total_"))
    and c not in target_candidates
]

print("\n3. POTENTIAL HOUSEHOLD FEATURES")
for col in characteristics:
    print(" -", col)

# 4. Save an audit report
audit = pd.DataFrame({
    "Variable": df.columns,
    "Unique_Values": [
        df[c].nunique(dropna=False) for c in df.columns
    ],
    "Missing_Values": [
        df[c].isna().sum() for c in df.columns
    ],
    "Constant": [
        df[c].nunique(dropna=False) <= 1 for c in df.columns
    ],
    "Potential_Target": [
        c in target_candidates for c in df.columns
    ]
})

audit.to_csv(OUTPUT_PATH, index=False)

print("\nAudit report saved:", OUTPUT_PATH)
print("\n========== AUDIT COMPLETED ==========\n")
