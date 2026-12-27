
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
CLUSTER_PATH = ROOT / "data" / "processed" / "household_clusters.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent dark theme
plt.rcParams.update({
    "figure.facecolor": "#1f232c",
    "axes.facecolor": "#262b36",
    "axes.edgecolor": "#596273",
    "axes.labelcolor": "#e5e7eb",
    "text.color": "#f3f4f6",
    "xtick.color": "#d1d5db",
    "ytick.color": "#d1d5db",
    "grid.color": "#454c5a",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
})

# --------------------------------------------------
# 2. LOAD AND MERGE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
clusters = pd.read_csv(CLUSTER_PATH)

data = df.merge(
    clusters[["Nores", "Cluster"]],
    on="Nores",
    how="inner"
)

# --------------------------------------------------
# 3. HOUSEHOLD DISTRIBUTION BY CLUSTER
# --------------------------------------------------

cluster_counts = data["Cluster"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(7, 5))

cluster_counts.plot(
    kind="bar",
    ax=ax,
    color="#79aaf5",
    width=0.6
)

ax.set_title("Number of Households per Cluster", pad=15)
ax.set_xlabel("Cluster")
ax.set_ylabel("Number of Households")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

for container in ax.containers:
    ax.bar_label(container, color="white", padding=4)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "cluster_sizes.png",
    dpi=300,
    facecolor=fig.get_facecolor()
)
plt.close(fig)

# --------------------------------------------------
# 4. HOUSEHOLD SIZE BY CLUSTER
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

data.boxplot(
    column="JART",
    by="Cluster",
    ax=ax,
    patch_artist=True,
    boxprops={"facecolor": "#79aaf5", "alpha": 0.8},
    medianprops={"color": "#fbbf24", "linewidth": 2},
    whiskerprops={"color": "#d1d5db"},
    capprops={"color": "#d1d5db"},
    flierprops={
        "marker": "o",
        "markerfacecolor": "#f59e0b",
        "markeredgecolor": "#f59e0b",
        "alpha": 0.7
    }
)

ax.set_title("Household Size by Cluster", pad=15)
fig.suptitle("")
ax.set_xlabel("Cluster")
ax.set_ylabel("Number of Household Members")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "household_size_by_cluster.png",
    dpi=300,
    facecolor=fig.get_facecolor()
)
plt.close(fig)

# --------------------------------------------------
# 5. ANNUAL FOOD WASTE BY CLUSTER
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

data.boxplot(
    column="Total_FW_perkap_thn_bobot_ART",
    by="Cluster",
    ax=ax,
    patch_artist=True,
    boxprops={"facecolor": "#a8e66b", "alpha": 0.8},
    medianprops={"color": "#fbbf24", "linewidth": 2},
    whiskerprops={"color": "#d1d5db"},
    capprops={"color": "#d1d5db"},
    flierprops={
        "marker": "o",
        "markerfacecolor": "#f59e0b",
        "markeredgecolor": "#f59e0b",
        "alpha": 0.7
    }
)

ax.set_title("Annual Food Waste by Cluster", pad=15)
fig.suptitle("")
ax.set_xlabel("Cluster")
ax.set_ylabel("Food Waste (kg/person/year)")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "food_waste_by_cluster.png",
    dpi=300,
    facecolor=fig.get_facecolor()
)
plt.close(fig)

# --------------------------------------------------
# 6. REGIONAL DISTRIBUTION BY CLUSTER (%)
# --------------------------------------------------

region_table = pd.crosstab(
    data["Cluster"],
    data["Wilayah"],
    normalize="index"
) * 100

fig, ax = plt.subplots(figsize=(7, 5))

region_table.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["#79aaf5", "#f4a261"],
    width=0.6
)

ax.set_title("Regional Composition by Cluster", pad=15)
ax.set_xlabel("Cluster")
ax.set_ylabel("Percentage of Households (%)")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(title="Region")

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "region_by_cluster.png",
    dpi=300,
    facecolor=fig.get_facecolor()
)
plt.close(fig)

# --------------------------------------------------
# 7. COMPLETION
# --------------------------------------------------

print("CLUSTER VISUALIZATIONS CREATED")
print("=" * 40)

for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)

print("\nSaved in:", OUTPUT_DIR)
