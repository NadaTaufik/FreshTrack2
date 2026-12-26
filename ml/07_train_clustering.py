
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "household_clusters.csv"
MODEL_PATH = ROOT / "models" / "freshtrack_clustering.pkl"

df = pd.read_csv(DATA_PATH)

# Use household characteristics only
X = df.drop(columns=[
    "Nores",
    "Total_FW_perkap_thn_bobot_ART"
])

categorical_features = [
    "Wilayah",
    "Pddkn_suami",
    "Pddkn_istri"
]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# Numerical preprocessing: impute and scale
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing: impute and encode
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Transform the household data
X_processed = preprocessor.fit_transform(X)

# Compare possible cluster counts
print("TESTING CLUSTER NUMBERS")
print("=" * 40)

scores = {}

for k in range(2, 6):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_processed)
    score = silhouette_score(X_processed, labels)

    scores[k] = score

    print(f"{k} clusters - Silhouette Score: {score:.4f}")

# Select the number of clusters with the highest score
best_k = max(scores, key=scores.get)

print("\nBest number of clusters:", best_k)

# Train final clustering model
final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_kmeans.fit_predict(X_processed)

# Save household cluster assignments
results = df[["Nores", "Total_FW_perkap_thn_bobot_ART"]].copy()
results["Cluster"] = cluster_labels

results.to_csv(OUTPUT_PATH, index=False)

# Save preprocessing and clustering together
full_model = Pipeline([
    ("preprocessor", preprocessor),
    ("clustering", final_kmeans)
])

joblib.dump(full_model, MODEL_PATH)

print("\nCLUSTER DISTRIBUTION")
print(results["Cluster"].value_counts().sort_index())

print("\nAVERAGE FOOD WASTE PER CLUSTER")
print(
    results.groupby("Cluster")[
        "Total_FW_perkap_thn_bobot_ART"
    ].mean().round(2)
)

print("\nSaved cluster assignments to:", OUTPUT_PATH)
print("Saved clustering model to:", MODEL_PATH)
