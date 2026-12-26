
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
    page_title="FreshTrack | Food Waste Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM DESIGN SYSTEM
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --background: #0D1117;
    --surface: #161B22;
    --surface-light: #212936;
    --border: #303B4B;
    --blue: #2F81F7;
    --blue-light: #58A6FF;
    --green: #A3E635;
    --text: #E6EDF3;
    --muted: #8B949E;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(13, 17, 23, 0.9);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: #101722;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] h1 {
    font-size: 1.35rem;
    font-weight: 800;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 7px 10px;
    border-radius: 8px;
}

h1, h2, h3 {
    color: var(--text) !important;
    letter-spacing: -0.5px;
}

p, label {
    color: #B7C2D0;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #14243B 0%, #172C4C 55%, #102A32 100%);
    border: 1px solid #30445D;
    border-radius: 20px;
    padding: 32px 36px;
    margin-bottom: 28px;
    min-height: 190px;
}

.hero h1 {
    font-size: 2.5rem;
    font-weight: 800;
    margin: 0;
    color: white !important;
}

.hero p {
    color: #B8C8DB;
    margin-top: 10px;
    font-size: 1rem;
}

.hero-tag {
    display: inline-block;
    padding: 6px 11px;
    border: 1px solid #42658A;
    border-radius: 20px;
    color: #8FC5FF;
    font-size: 0.75rem;
    margin-bottom: 15px;
    background: #1B3655;
}

.produce {
    position: absolute;
    right: 8%;
    top: 20px;
    font-size: 3.5rem;
    display: flex;
    gap: 12px;
    animation: float 4s ease-in-out infinite;
}

.produce span:nth-child(2) {
    animation: float 4.5s ease-in-out infinite reverse;
}

.produce span:nth-child(3) {
    animation: float 5s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0px) rotate(-3deg); }
    50% { transform: translateY(-13px) rotate(4deg); }
}

.section-label {
    color: var(--blue-light);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 19px 20px;
    transition: border-color 0.2s, transform 0.2s;
}

div[data-testid="stMetric"]:hover {
    border-color: var(--blue);
    transform: translateY(-3px);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
}

div[data-testid="stMetricValue"] {
    color: white;
    font-weight: 700;
}

div[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: var(--blue);
    color: white;
    border: 1px solid #438EF5;
    border-radius: 9px;
    padding: 9px 20px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1F6FEB;
    border-color: #79C0FF;
    transform: translateY(-2px);
    color: white;
}

input, textarea {
    background-color: var(--surface-light) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

hr {
    border-color: var(--border);
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    color: #718096;
    font-size: 0.8rem;
    text-align: center;
    padding: 24px 0 5px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA AND MODEL LOADING
# --------------------------------------------------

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


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🌱 FreshTrack")
    st.caption("Food Waste Intelligence Platform")
    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Explore the platform",
        [
            "Overview",
            "Food Waste Prediction",
            "Household Classification",
            "Cluster Analysis"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**PROJECT STATUS**")
    st.markdown("🟢 Machine learning models loaded")
    st.markdown("🔵 Dataset connected")

    st.divider()
    st.caption("FreshTrack | Machine Learning Project")
    st.caption("Household Food Waste Analysis")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

def show_hero():
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ SMART FOOD WASTE ANALYTICS</div>
        <div class="produce">
            <span>🥑</span>
            <span>🍊</span>
            <span>🥦</span>
        </div>
        <h1>FreshTrack</h1>
        <p>Understand food waste. Discover patterns. Build a fresher future.</p>
    </div>
    """, unsafe_allow_html=True)


show_hero()


# --------------------------------------------------
# FEATURE PREPARATION
# --------------------------------------------------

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

    st.markdown("### 🏠 Household Information")
    st.caption("Enter household characteristics to analyze food waste.")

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
                    feature.replace("_", " ").title(),
                    options
                )

            else:
                median = float(df[feature].median())
                minimum = float(df[feature].min())
                maximum = float(df[feature].max())

                values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=median
                )

    return pd.DataFrame([values], columns=features)


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown('<div class="section-label">YOUR DASHBOARD</div>',
                unsafe_allow_html=True)
    st.header("Dashboard Overview")
    st.write("A snapshot of household food waste across the dataset.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🏠 Households", f"{len(df):,}")
    col2.metric("♻️ Average Food Waste", f"{df[TARGET].mean():.2f} kg")
    col3.metric("🎯 Regression R²", "0.9081")
    col4.metric("📊 Classification Accuracy", "86.05%")

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:
        st.subheader("📈 Food Waste Distribution")
        st.bar_chart(
            df[TARGET].value_counts(bins=10).sort_index(),
            color="#58A6FF"
        )

    with right:
        st.subheader("🌱 Project Snapshot")
        st.markdown("""
        **FreshTrack combines three machine learning approaches:**

        - 🔵 Regression — estimate annual food waste.
        - 🟢 Classification — identify low or high waste groups.
        - 🟠 Clustering — discover household profiles.
        """)

        st.info(
            "Measurements are expressed in kg/person/year."
        )

    st.divider()

    st.subheader("🗂️ Household Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.caption("Showing the first 10 records of the research dataset.")


# --------------------------------------------------
# PAGE 2: REGRESSION
# --------------------------------------------------

elif page == "Food Waste Prediction":

    st.markdown('<div class="section-label">MACHINE LEARNING / REGRESSION</div>',
                unsafe_allow_html=True)
    st.header("Annual Food Waste Prediction")
    st.write(
        "Estimate annual food waste per person using household characteristics."
    )

    with st.form("regression_form"):
        household = get_household_input()
        submitted = st.form_submit_button("✨ Predict Food Waste")

    if submitted:
        prediction = regression_model.predict(household)[0]

        st.success("Prediction completed successfully!")

        st.metric(
            "Estimated Annual Food Waste",
            f"{prediction:.2f} kg/person/year"
        )

        st.progress(
            min(max(float(prediction) / 150, 0.0), 1.0),
            text="Position relative to the dataset's observed range"
        )

        st.caption(
            "This is a model estimate based on the household "
            "characteristics entered, not a measurement of actual waste."
        )


# --------------------------------------------------
# PAGE 3: CLASSIFICATION
# --------------------------------------------------

elif page == "Household Classification":

    st.markdown('<div class="section-label">MACHINE LEARNING / CLASSIFICATION</div>',
                unsafe_allow_html=True)
    st.header("Household Food Waste Classification")
    st.write(
        "Determine whether a household belongs to the low or high "
        "food-waste group."
    )

    with st.form("classification_form"):
        household = get_household_input()
        submitted = st.form_submit_button("🔍 Classify Household")

    if submitted:
        prediction = classification_model.predict(household)[0]

        label = "High" if prediction == 1 else "Low"

        if prediction == 1:
            st.warning(f"Predicted category: {label} food waste")
        else:
            st.success(f"Predicted category: {label} food waste")

        st.metric(
            "Classification Threshold",
            f"{THRESHOLD} kg/person/year"
        )

        st.caption(
            "Low and High are relative categories defined using "
            "the dataset median, not official risk categories."
        )


# --------------------------------------------------
# PAGE 4: CLUSTER ANALYSIS
# --------------------------------------------------

elif page == "Cluster Analysis":

    st.markdown('<div class="section-label">MACHINE LEARNING / CLUSTERING</div>',
                unsafe_allow_html=True)
    st.header("Household Cluster Analysis")
    st.write(
        "Explore household profiles and discover patterns in food waste."
    )

    clusters = pd.read_csv(CLUSTER_PATH)

    col1, col2 = st.columns(2)

    col1.metric("🔵 Number of Clusters", clusters["Cluster"].nunique())
    col2.metric("📐 Silhouette Score", "0.1752")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Household Distribution")
        st.bar_chart(
            clusters["Cluster"].value_counts().sort_index(),
            color="#58A6FF"
        )

    with right:
        st.subheader("Average Food Waste per Cluster")
        st.bar_chart(
            clusters.groupby("Cluster")[TARGET].mean(),
            color="#A3E635"
        )

    st.divider()

    st.subheader("📊 Cluster Visualizations")

    charts = [
        ("Cluster Sizes", "cluster_sizes.png"),
        ("Household Size", "household_size_by_cluster.png"),
        ("Food Waste by Cluster", "food_waste_by_cluster.png"),
        ("Regional Distribution", "region_by_cluster.png")
    ]

    for title, filename in charts:
        image_path = FIGURES / filename

        if image_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(image_path), use_container_width=True)

    st.info(
        "The silhouette score indicates weak cluster separation. "
        "Interpret these clusters as exploratory household profiles."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    🌱 FreshTrack · Household Food Waste Intelligence<br>
    Built with Python, Streamlit and Machine Learning
</div>
""", unsafe_allow_html=True)
