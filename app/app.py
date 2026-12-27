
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



# --------------------------------------------------
# DATA AND MODEL LOADING
# --------------------------------------------------

required_files = [
    DATA_PATH,
    CLUSTER_PATH,
    REGRESSION_MODEL,
    CLASSIFICATION_MODEL,
    CLUSTERING_MODEL
]

missing_files = [
    str(path.relative_to(ROOT))
    for path in required_files
    if not path.exists()
]

if missing_files:
    st.error("FreshTrack cannot start because required files are missing.")

    st.markdown("**Missing files:**")
    for filename in missing_files:
        st.markdown(f"- `{filename}`")

    st.info(
        "Please prepare the dataset and train the required "
        "machine learning models before launching the application."
    )

    st.stop()

try:
    df = load_data()
    regression_model, classification_model, clustering_model = load_models()

except Exception as error:
    st.error("An error occurred while loading the dataset or models.")
    st.exception(error)
    st.stop()



# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------


with st.sidebar:
    st.markdown("## 🌱 FreshTrack")
    st.caption("Household Food Waste Analytics")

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

    st.caption("FreshTrack2 | Machine Learning Project")
    st.caption("Developed by Nada Taufik Shahbal and Laraib Arshad")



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

    display_labels = {
        "Wilayah": "Region",
        "JART": "Household Size",
        "Usia_suami": "Husband's Age (years)",
        "Pddkn_suami": "Husband's Education Level",
        "Usia_istri": "Wife's Age (years)",
        "Pddkn_istri": "Wife's Education Level",
        "pdpt_perkap": "Per Capita Income",
        "Penglu_pangan_perkap": "Per Capita Food Expenditure",
        "Penglu_nonpangan_perkap": "Per Capita Non-Food Expenditure"
    }

    for i, feature in enumerate(features):
        container = col1 if i % 2 == 0 else col2

        with container:
            label = display_labels[feature]

            if feature in categorical_features:
                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                values[feature] = st.selectbox(
                    label,
                    options,
                    help="Select the category recorded in the research dataset."
                )

            else:
                median = float(df[feature].median())
                minimum = float(df[feature].min())
                maximum = float(df[feature].max())

                values[feature] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=median,
                    help="Use values within the observed dataset range."
                )

    return pd.DataFrame([values], columns=features)



# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------


if page == "Overview":
    st.markdown("YOUR DASHBOARD", unsafe_allow_html=True)
    st.header("Dashboard Overview")
    st.write(
        "Explore household food waste patterns, statistics, "
        "and insights from the research dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🏠 Total Households", f"{len(df):,}")
    col2.metric(
        "♻️ Average Annual Food Waste",
        f"{df[TARGET].mean():.2f} kg"
    )
    col3.metric("🎯 Regression R² Score", "0.9081")
    col4.metric("📊 Classification Accuracy", "86.05%")

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:
        st.subheader("📈 Annual Food Waste Distribution")
        st.caption("Distribution of food waste per person per year.")

        
        import plotly.express as px

        fig = px.histogram(
            df,
            x=TARGET,
            nbins=10,
            labels={
                TARGET: "Annual Food Waste (kg/person/year)"
            },
            color_discrete_sequence=["#58A6FF"]
        )

        fig.update_layout(
            xaxis_title="Annual Food Waste (kg/person/year)",
            yaxis_title="Number of Households",
            template="plotly_dark",
            showlegend=False,
            height=420,
            margin=dict(l=20, r=20, t=35, b=20),
            bargap=0.08
        )

        st.plotly_chart(fig, use_container_width=True)


    with right:
        
        st.subheader("🌱 Project Snapshot")

        st.metric("Research Dataset", f"{len(df)} Households")

        st.markdown("""
        **Three Machine Learning Approaches**

        🔵 **Regression**

        Estimates annual food waste per person.

        🟢 **Classification**

        Groups households into relatively low or high food-waste categories.

        🟠 **Clustering**

        Explores household characteristics and identifies potential household profiles.
        """)

        st.caption(
            "Analysis is based on the available research dataset."
        )


        st.info(
            "Food waste measurements are expressed in kg/person/year."
        )


    st.divider()

    st.subheader("📁 Research Dataset")

    
    display_columns = {
        "Nores": "Household ID",
        "Wilayah": "Region",
        "JART": "Household Size",
        "Usia_suami": "Husband's Age (years)",
        "Pddkn_suami": "Husband's Education Level",
        "Usia_istri": "Wife's Age (years)",
        "Pddkn_istri": "Wife's Education Level",
        "pdpt_perkap": "Per Capita Income",
        "Penglu_pangan_perkap": "Per Capita Food Expenditure",
        "Penglu_nonpangan_perkap": "Per Capita Non-Food Expenditure",
        "Total_FW_perkap_thn_bobot_ART": "Annual Food Waste per Person"
    }


    display_df = df.head(10).rename(columns=display_columns)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Preview of the first 10 household records in the research dataset."
    )


# --------------------------------------------------
# PAGE 2: REGRESSION
# --------------------------------------------------


elif page == "Food Waste Prediction":
    st.markdown(
        "MACHINE LEARNING / REGRESSION",
        unsafe_allow_html=True
    )

    st.header("Annual Food Waste Prediction")
    st.write(
        "Estimate the annual amount of food waste per person "
        "based on household characteristics."
    )

    st.info(
        "Enter the household information below to generate "
        "a machine learning-based estimate."
    )

    with st.form("regression_form"):
        household = get_household_input()
        submitted = st.form_submit_button(
            "✨ Generate Food Waste Estimate",
            use_container_width=True
        )

    if submitted:
        prediction = regression_model.predict(household)[0]

        st.success("Prediction generated successfully!")

        st.metric(
            "Estimated Annual Food Waste",
            f"{prediction:.2f} kg/person/year"
        )

        st.progress(
            min(max(float(prediction) / 150, 0.0), 1.0),
            text="Position relative to the dataset's observed range"
        )

        st.caption(
            "This result is an estimate generated by the trained "
            "machine learning model. It is not a direct measurement "
            "of actual household food waste."
        )


# --------------------------------------------------
# PAGE 3: CLASSIFICATION
# --------------------------------------------------


elif page == "Household Classification":
    st.markdown(
        "MACHINE LEARNING / CLASSIFICATION",
        unsafe_allow_html=True
    )

    st.header("Household Food Waste Classification")
    st.write(
        "Classify a household into a low or high food-waste "
        "category based on its characteristics."
    )

    st.info(
        "Enter household information to determine the predicted "
        "food-waste category."
    )

    with st.form("classification_form"):
        household = get_household_input()
        submitted = st.form_submit_button(
            "🔍 Classify Household",
            use_container_width=True
        )

    if submitted:
        prediction = classification_model.predict(household)[0]
        label = "High" if prediction == 1 else "Low"

        if prediction == 1:
            st.warning(f"Predicted Category: {label} Food Waste")
        else:
            st.success(f"Predicted Category: {label} Food Waste")

        st.metric(
            "Dataset Median Threshold",
            f"{THRESHOLD:.1f} kg/person/year"
        )

        st.caption(
            "Low and High are relative categories defined using "
            "the dataset median. They are not official food-waste "
            "risk categories."
        )




# --------------------------------------------------
# PAGE 4: CLUSTER ANALYSIS
# --------------------------------------------------
elif page == "Cluster Analysis":
    st.markdown(
        "MACHINE LEARNING / CLUSTERING",
        unsafe_allow_html=True
    )

    st.header("Household Cluster Analysis")
    st.write(
        "Explore household profiles based on demographic "
        "and economic characteristics using K-Means clustering."
    )

    clusters = pd.read_csv(CLUSTER_PATH)

    cluster_data = df.merge(
        clusters[["Nores", "Cluster"]],
        on="Nores",
        how="inner"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "🔵 Number of Household Clusters",
        clusters["Cluster"].nunique()
    )

    col2.metric(
        "📐 Silhouette Score",
        "0.1752"
    )

    st.caption(
        "The silhouette score measures how well-separated "
        "the clusters are. Higher scores generally indicate "
        "better-defined clusters."
    )

    
    # UNDERSTANDING THE CLUSTERS
    st.divider()
    st.subheader("Understanding the Household Clusters")

    profiles = cluster_data.groupby("Cluster").agg(
        household_size=("JART", "mean"),
        husband_age=("Usia_suami", "mean"),
        wife_age=("Usia_istri", "mean"),
        income=("pdpt_perkap", "mean"),
        food_expenditure=("Penglu_pangan_perkap", "mean"),
        nonfood_expenditure=("Penglu_nonpangan_perkap", "mean")
    )

    cluster_counts = cluster_data["Cluster"].value_counts()
    total_households = len(cluster_data)

    profile_cols = st.columns(len(profiles))

    for col, (cluster_id, profile) in zip(
        profile_cols, profiles.iterrows()
    ):
        with col:
            st.markdown(f"### Cluster {cluster_id}")

            if cluster_id == 0:
                st.write(
                    "Generally larger and younger households, "
                    "with lower average income and expenditure."
                )
            else:
                st.write(
                    "Generally smaller and older households, "
                    "with higher average income and expenditure."
                )

            count = int(cluster_counts.loc[cluster_id])
            percentage = (count / total_households) * 100

            st.metric(
                "Households in Cluster",
                f"{count} ({percentage:.1f}%)"
            )

            st.metric(
                "Average Household Size",
                f"{profile['household_size']:.2f} members"
            )

            average_age = (
                profile["husband_age"] + profile["wife_age"]
            ) / 2

            st.metric(
                "Average Adult Age",
                f"{average_age:.1f} years"
            )

    st.info(
        "Both clusters have nearly identical average annual "
        "food waste. The clusters describe household "
        "characteristics, not high- and low-waste groups."
    )

    st.divider()


    # CLUSTER CHARTS
    left, right = st.columns(2)

    with left:
        st.subheader("Household Distribution by Cluster")
        st.bar_chart(
            clusters["Cluster"].value_counts().sort_index(),
            color="#58A6FF"
        )

    with right:
        st.subheader("Average Annual Food Waste by Cluster")
        st.bar_chart(
            cluster_data.groupby("Cluster")[TARGET].mean(),
            color="#A3E635"
        )

    st.caption(
        "Food waste is measured in kg/person/year. "
        "Similar averages do not necessarily indicate "
        "meaningful differences between household profiles."
    )

    st.divider()

    st.subheader("📊 Cluster Visualizations")

    charts = [
        ("Household Distribution", "cluster_sizes.png"),
        ("Household Size by Cluster", "household_size_by_cluster.png"),
        ("Annual Food Waste by Cluster", "food_waste_by_cluster.png"),
        ("Regional Distribution by Cluster", "region_by_cluster.png")
    ]

    for title, filename in charts:
        image_path = FIGURES / filename

        if image_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(image_path), use_container_width=True)

    st.info(
        "The silhouette score of 0.1752 indicates weak cluster "
        "separation. Treat these results as exploratory household "
        "profiles rather than clearly distinct groups."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------


st.divider()

st.markdown("""
<div style="text-align: center; padding: 20px 0;">
    <h3>🌱 FreshTrack2</h3>
    <p>Household Food Waste Analytics</p>
    <p>Built with Python, Streamlit, and Machine Learning</p>
    <p style="font-size: 13px; opacity: 0.7;">
        Developed by Nada Taufik Shahbal and Laraib Arshad
    </p>
</div>
""", unsafe_allow_html=True)