
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
MODEL_PATH = ROOT / "models" / "freshtrack_regression.pkl"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[
    "Nores",
    "Total_FW_perkap_thn_bobot_ART"
])

y = df["Total_FW_perkap_thn_bobot_ART"]

# Reproduce the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Load trained model
model = joblib.load(MODEL_PATH)

predictions = model.predict(X_test)

# Chart 1: Actual vs predicted
plt.figure(figsize=(7, 5))
plt.scatter(y_test, predictions)

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Food Waste")
plt.xlabel("Actual Food Waste (kg/person/year)")
plt.ylabel("Predicted Food Waste (kg/person/year)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=300)
plt.close()

# Chart 2: Prediction errors
errors = y_test - predictions

plt.figure(figsize=(7, 5))
plt.scatter(predictions, errors)
plt.axhline(y=0, linestyle="--")

plt.title("Regression Prediction Errors")
plt.xlabel("Predicted Food Waste")
plt.ylabel("Prediction Error")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "regression_errors.png", dpi=300)
plt.close()

print("REGRESSION VISUALIZATIONS CREATED")
print("=" * 40)
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2:", round(r2_score(y_test, predictions), 4))

print("\nSaved charts:")
print("- actual_vs_predicted.png")
print("- regression_errors.png")
