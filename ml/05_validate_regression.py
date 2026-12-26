
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[
    "Nores",
    "Total_FW_perkap_thn_bobot_ART"
])

y = df["Total_FW_perkap_thn_bobot_ART"]

categorical_features = [
    "Wilayah",
    "Pddkn_suami",
    "Pddkn_istri"
]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=5
    ))
])

cv = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring={
        "mae": "neg_mean_absolute_error",
        "r2": "r2"
    }
)

mae_scores = -scores["test_mae"]
r2_scores = scores["test_r2"]

print("5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 40)

print("MAE per fold:", mae_scores.round(2))
print("Average MAE:", round(mae_scores.mean(), 2))
print("MAE standard deviation:", round(mae_scores.std(), 2))

print("\nR2 per fold:", r2_scores.round(4))
print("Average R2:", round(r2_scores.mean(), 4))
print("R2 standard deviation:", round(r2_scores.std(), 4))
