
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
MODEL_PATH = ROOT / "models" / "freshtrack_classification.pkl"

df = pd.read_csv(DATA_PATH)

# Define the target and input features
target = "Total_FW_perkap_thn_bobot_ART"

X = df.drop(columns=["Nores", target])
y_continuous = df[target]

# Define relative food-waste categories using the dataset median
threshold = 69.1

y = (y_continuous >= threshold).astype(int)

# 0 = Low, 1 = High
print("CLASS DISTRIBUTION")
print(y.map({0: "Low", 1: "High"}).value_counts())

# Identify categorical and numerical features
categorical_features = [
    "Wilayah",
    "Pddkn_suami",
    "Pddkn_istri"
]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Build classification pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=5,
        class_weight="balanced"
    ))
])

# Split data while preserving class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
print("\nTraining Random Forest Classifier...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\nCLASSIFICATION RESULTS")
print("=" * 40)

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Low", "High"],
    zero_division=0
))

# Save model
ROOT.joinpath("models").mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\nClassification model saved to:", MODEL_PATH)
print("Classification threshold:", threshold)
