
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
MODEL_PATH = ROOT / "models" / "freshtrack_classification.pkl"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

target = "Total_FW_perkap_thn_bobot_ART"

X = df.drop(columns=["Nores", target])
y = (df[target] >= 69.1).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_PATH)
predictions = model.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Low", "High"],
    yticklabels=["Low", "High"]
)

plt.title("FreshTrack Classification Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classification_confusion_matrix.png",
    dpi=300
)

plt.close()

print("CLASSIFICATION VISUALIZATION CREATED")
print("=" * 40)
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Low", "High"]
))

print("\nSaved: classification_confusion_matrix.png")
