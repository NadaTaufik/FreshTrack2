
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
CLUSTER_PATH = ROOT / "data" / "processed" / "household_clusters.csv"

REGRESSION_MODEL = ROOT / "models" / "freshtrack_regression.pkl"
CLASSIFICATION_MODEL = ROOT / "models" / "freshtrack_classification.pkl"
CLUSTERING_MODEL = ROOT / "models" / "freshtrack_clustering.pkl"

FIGURES = ROOT / "reports" / "figures"

TARGET = "Total_FW_perkap_thn_bobot_ART"
THRESHOLD = 69.1

st.set_page_config(
    page_title="FreshTrack",
    page_icon="🌱",
    layout="wide"
)

# Load data and models
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_models():
    return (
        joblib.load(REGRESSION_MODEL),
        joblib.load(CLASSIFICATION_MODEL),
        joblib.load(CLUSTERING_MODEL)
    )

df = load_data()
regression_model, classification_model, clustering_model = load_models()

st.title("🌱 FreshTrack")
st.caption("Household Food Waste Analysis & Prediction")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Overview",
        "Food Waste Prediction",
        "Household Classification",
        "Cluster Analysis"
    ]
)

# Feature preparation
features = [
    "Wilayah",
    "JART",
    "Usia_suami",
    "Pddkn_suami",
    "Usia_istri",
    "Pddkn_istri",
    "pdpt_perkap",
    "Penglu_pangan_perkap",
    "Penglu_nonpangan_perkap"
]

def get_household_input():
    values = {}

    st.subheader("Household Information")

    col1, col2 = st.columns(2)

    categorical_features = [
        "Wilayah",
        "Pddkn_suami",
        "Pddkn_istri"
    ]

    for i, feature in enumerate(features):
        container = col1 if i % 2 == 0 else col2

        with container:
            if feature in categorical_features:
                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                values[feature] = st.selectbox(
                    feature,
                    options
                )

            else:
                median = float(df[feature].median())
                minimum = float(df[feature].min())
                maximum = float(df[feature].max())

                values[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=median
                )

    return pd.DataFrame([values], columns=features)


# PAGE 1: OVERVIEW
if page == "Overview":

    st.header("Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Households", len(df))
    col2.metric("Average Food Waste", f"{df[TARGET].mean():.2f}")
    col3.metric("Regression R²", "0.9081")
    col4.metric("Classification Accuracy", "86.05%")

    st.divider()

    st.subheader("Food Waste Distribution")

    st.bar_chart(
        df[TARGET].value_counts(bins=10).sort_index()
    )

    st.subheader("Household Dataset")

    st.dataframe(df.head(10), use_container_width=True)

    st.info(
        "Food waste measurements are expressed in "
        "kg/person/year."
    )


# PAGE 2: REGRESSION
elif page == "Food Waste Prediction":

    st.header("Annual Food Waste Prediction")

    st.write(
        "Enter household characteristics to estimate "
        "annual food waste per person."
    )

    with st.form("regression_form"):
        household = get_household_input()
        submitted = st.form_submit_button("Predict Food Waste")

    if submitted:
        prediction = regression_model.predict(household)[0]

        st.success("Prediction completed!")

        st.metric(
            "Estimated Annual Food Waste",
            f"{prediction:.2f} kg/person/year"
        )

        st.caption(
            "This estimate is based on the trained Random Forest "
            "model and the characteristics entered."
        )


# PAGE 3: CLASSIFICATION
elif page == "Household Classification":

    st.header("Household Food Waste Classification")

    st.write(
        "Classify a household into a Low or High food-waste "
        "group using the dataset median as the threshold."
    )

    with st.form("classification_form"):
        household = get_household_input()
        submitted = st.form_submit_button("Classify Household")

    if submitted:
        prediction = classification_model.predict(household)[0]

        label = "High" if prediction == 1 else "Low"

        if prediction == 1:
            st.warning(f"Predicted category: {label} food waste")
        else:
            st.success(f"Predicted category: {label} food waste")

        st.write(f"Classification threshold: {THRESHOLD} kg/person/year")

        st.caption(
            "Low and High are relative categories defined by "
            "the dataset median, not official risk categories."
        )


# PAGE 4: CLUSTER ANALYSIS
elif page == "Cluster Analysis":

    st.header("Household Cluster Analysis")

    clusters = pd.read_csv(CLUSTER_PATH)

    col1, col2 = st.columns(2)

    col1.metric("Number of Clusters", clusters["Cluster"].nunique())
    col2.metric("Silhouette Score", "0.1752")

    st.subheader("Household Distribution")

    st.bar_chart(clusters["Cluster"].value_counts().sort_index())

    st.subheader("Average Food Waste per Cluster")

    st.bar_chart(
        clusters.groupby("Cluster")[TARGET].mean()
    )

    st.subheader("Cluster Visualizations")

    charts = [
        ("Cluster Sizes", "cluster_sizes.png"),
        ("Household Size", "household_size_by_cluster.png"),
        ("Food Waste by Cluster", "food_waste_by_cluster.png"),
        ("Regional Distribution", "region_by_cluster.png")
    ]

    for title, filename in charts:
        image_path = FIGURES / filename

        if image_path.exists():
            st.subheader(title)
            st.image(str(image_path), use_container_width=True)

    st.caption(
        "The low silhouette score indicates weak separation. "
        "Interpret clusters as exploratory household profiles."
    )

st.sidebar.divider()
st.sidebar.caption("FreshTrack | Machine Learning Project")
