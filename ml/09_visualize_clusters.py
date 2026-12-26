
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
CLUSTER_PATH = ROOT / "data" / "processed" / "household_clusters.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

data = df.merge(
    clusters[["Nores", "Cluster"]],
    on="Nores"
)

# 1. Cluster sizes
cluster_counts = data["Cluster"].value_counts().sort_index()

plt.figure(figsize=(7, 5))
cluster_counts.plot(kind="bar")
plt.title("Number of Households per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Households")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cluster_sizes.png", dpi=300)
plt.close()

# 2. Household size by cluster
plt.figure(figsize=(7, 5))
data.boxplot(
    column="JART",
    by="Cluster"
)
plt.title("Household Size by Cluster")
plt.suptitle("")
plt.xlabel("Cluster")
plt.ylabel("Number of Household Members")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "household_size_by_cluster.png", dpi=300)
plt.close()

# 3. Annual food waste by cluster
plt.figure(figsize=(7, 5))
data.boxplot(
    column="Total_FW_perkap_thn_bobot_ART",
    by="Cluster"
)
plt.title("Annual Food Waste by Cluster")
plt.suptitle("")
plt.xlabel("Cluster")
plt.ylabel("Food Waste (kg/person/year)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "food_waste_by_cluster.png", dpi=300)
plt.close()

# 4. Regional distribution
region_table = pd.crosstab(
    data["Cluster"],
    data["Wilayah"]
)

region_table.plot(
    kind="bar",
    stacked=True,
    figsize=(7, 5)
)

plt.title("Regional Distribution by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Households")
plt.xticks(rotation=0)
plt.legend(title="Region")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "region_by_cluster.png", dpi=300)
plt.close()

print("CLUSTER VISUALIZATIONS CREATED")
print("=" * 40)

for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)

print("\nSaved in:", OUTPUT_DIR)
