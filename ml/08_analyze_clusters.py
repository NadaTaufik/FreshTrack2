
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
CLUSTER_PATH = ROOT / "data" / "processed" / "household_clusters.csv"
OUTPUT_PATH = ROOT / "reports" / "cluster_profiles.csv"

df = pd.read_csv(DATA_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

# Combine household information with cluster assignments
data = df.merge(
    clusters[["Nores", "Cluster"]],
    on="Nores",
    how="inner"
)

# Numerical profile
numeric_columns = [
    "JART",
    "Usia_suami",
    "Usia_istri",
    "pdpt_perkap",
    "Penglu_pangan_perkap",
    "Penglu_nonpangan_perkap",
    "Total_FW_perkap_thn_bobot_ART"
]

print("HOUSEHOLD CLUSTER PROFILES")
print("=" * 50)

print("\nAverage numerical characteristics:")
print(
    data.groupby("Cluster")[numeric_columns]
    .mean()
    .round(2)
)

print("\nMedian characteristics:")
print(
    data.groupby("Cluster")[numeric_columns]
    .median()
    .round(2)
)

# Categorical profile
categorical_columns = [
    "Wilayah",
    "Pddkn_suami",
    "Pddkn_istri"
]

for column in categorical_columns:
    print(f"\nDistribution of {column}:")
    print(pd.crosstab(data["Cluster"], data[column]))

# Save cluster profiles
profile = data.groupby("Cluster")[numeric_columns].mean().round(2)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
profile.to_csv(OUTPUT_PATH)

print("\nCluster profiles saved to:", OUTPUT_PATH)
