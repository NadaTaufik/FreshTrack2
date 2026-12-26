
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "Data Food Waste_RD.xlsx"

# Inspect Excel workbook
excel = pd.ExcelFile(DATA_PATH)

print("\n========== WORKBOOK INSPECTION ==========\n")

print("AVAILABLE SHEETS:")
for sheet in excel.sheet_names:
    print("-", sheet)

# Inspect each sheet
for sheet in excel.sheet_names:

    data = pd.read_excel(DATA_PATH, sheet_name=sheet)

    print(f"\nSHEET: {sheet}")
    print("Dimensions:", data.shape)

    print("\nCOLUMN NAMES:")
    for i, col in enumerate(data.columns, 1):
        print(f"{i}. {col}")

    print("\nFIRST 5 ROWS:")
    print(data.head().to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========\n")
