# 🌱 FreshTrack2
### Household Food Waste Intelligence Platform

FreshTrack2 is a Python-based machine learning application designed to analyze household food waste through regression, classification, and clustering.

The platform uses household demographic and economic characteristics to estimate annual food waste, classify households into relative food-waste categories, and explore household profiles.

Built with Python, Scikit-learn, Pandas, and Streamlit.

---

## 1. Project Overview

Household food waste is an important environmental and economic issue. Understanding how household characteristics relate to food waste can support better awareness and data-driven decision-making.

FreshTrack2 explores this problem using machine learning techniques applied to household-level data.

### Project Objectives

- Analyze household food-waste patterns.
- Estimate annual food waste per person using household characteristics.
- Classify households into relative low and high food-waste categories.
- Discover household profiles through unsupervised clustering.
- Present analytical results through an interactive dashboard.

### Intended Users

- Students and academic researchers.
- Individuals interested in household food-waste patterns.
- Users exploring data-driven approaches to food-waste awareness.

---

## 2. Machine Learning Approaches

FreshTrack2 implements three machine learning approaches.

| Approach | Algorithm | Purpose |
|---|---|---|
| Regression | Random Forest Regressor | Estimate annual food waste |
| Classification | Random Forest Classifier | Predict relative food-waste category |
| Clustering | K-Means | Discover household profiles |

### A. Regression

Predicts annual household food waste per person using nine household characteristics.

**Target variable:** `Total_FW_perkap_thn_bobot_ART`

**Measurement unit:** kg/person/year.

### B. Classification

Classifies households into two relative categories:

- Low: below 69.1 kg/person/year.
- High: at least 69.1 kg/person/year.

The threshold is based on the dataset median. These categories are not official food-waste risk classifications.

### C. Clustering

Uses K-Means to group households based on demographic and economic characteristics.

The selected model produces two clusters. Food-waste measurements are excluded during cluster formation and used afterward to compare the resulting household groups.

---

## 3. Dataset and Features

The project uses a household food-waste dataset containing 215 observations and 54 original variables.

The supervised learning and clustering models use nine household characteristics:

| Feature | Description |
|---|---|
| `Wilayah` | Region |
| `JART` | Household size |
| `Usia_suami` | Husband's age |
| `Pddkn_suami` | Husband's education category |
| `Usia_istri` | Wife's age |
| `Pddkn_istri` | Wife's education category |
| `pdpt_perkap` | Income per capita |
| `Penglu_pangan_perkap` | Food expenditure per capita |
| `Penglu_nonpangan_perkap` | Non-food expenditure per capita |

The household identifier (`Nores`) is retained for traceability but excluded from model features.

Food-waste measurement variables are excluded from supervised model inputs to reduce target leakage.

### Data Preparation

The preprocessing workflow includes:

1. Loading the original Excel dataset.
2. Removing duplicate records.
3. Removing constant variables.
4. Excluding the duplicate target column.
5. Preserving household identifiers separately.
6. Handling missing values through model pipelines.
7. Encoding categorical variables.
8. Standardizing numerical features for clustering.

---

## 4. Model Evaluation

### Regression Results

The Random Forest regression model was evaluated using an 80/20 train-test split.

| Metric | Result |
|---|---:|
| MAE | 5.24 |
| MSE | 44.70 |
| RMSE | 6.69 |
| R² | 0.9081 |

Five-fold cross-validation:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| MAE | 5.49 | 0.28 |
| R² | 0.9099 | 0.0146 |

### Classification Results

The Random Forest classifier achieved:

| Metric | Result |
|---|---:|
| Accuracy | 86.05% |
| Precision (Low) | 0.86 |
| Recall (Low) | 0.86 |
| F1-score (Low) | 0.86 |
| Precision (High) | 0.86 |
| Recall (High) | 0.86 |
| F1-score (High) | 0.86 |

Confusion matrix:

| Actual / Predicted | Low | High |
|---|---:|---:|
| Low | 18 | 3 |
| High | 3 | 19 |

### Clustering Results

The selected K-Means model produced two household clusters.

| Cluster | Households | Average Food Waste |
|---|---:|---:|
| Cluster 0 | 120 | 69.25 |
| Cluster 1 | 95 | 69.23 |

**Silhouette Score:** 0.1752

The silhouette score indicates weak separation between the clusters. The groups should therefore be interpreted as exploratory household profiles rather than clearly distinct household types.

Although the clusters differ in demographic and economic characteristics, their average food-waste measurements are nearly identical.

---

## 5. Application Features

FreshTrack2 provides four interactive dashboard sections:

1. **Overview:** Dataset summary, key metrics, and food-waste distribution.
2. **Food Waste Prediction:** Estimates annual food waste based on household inputs.
3. **Household Classification:** Predicts relative low or high food-waste categories.
4. **Cluster Analysis:** Explores household groups and their characteristics.

---

## 6. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Plotly
- Joblib
- OpenPyXL

---

## 7. Project Structure

```text
FreshTrack2/
│
├── app/
│   ├── app.py
│   └── app_backup.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── ml/
│   ├── 01_preprocessing.py
│   ├── 02_prepare_features.py
│   ├── 03_train_test_split.py
│   ├── 04_train_regression.py
│   ├── 05_validate_regression.py
│   ├── 06_train_classification.py
│   ├── 07_train_clustering.py
│   ├── 08_analyze_clusters.py
│   ├── 09_visualize_clusters.py
│   ├── 10_visualize_regression.py
│   └── 11_visualize_classification.py
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── research/
├── requirements.txt
└── README.md
```

---

## 8. Installation and Setup

### Prerequisites

- Python 3.12 or higher.
- Git.
- Visual Studio Code (recommended).

### Step 1: Clone the repository

```bash
git clone https://github.com/NadaTaufik/FreshTrack2.git
cd FreshTrack2
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset and models

Place the original dataset at:

```text
data/raw/Data Food Waste_RD.xlsx
```

Run the preprocessing and feature preparation scripts, followed by the model training scripts, in the appropriate order.

The generated processed datasets, trained models, and report figures must be available in their expected project directories before launching the dashboard.

### Step 5: Run the application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

---

## 9. Limitations

- The dataset contains 215 household observations from a specific study context.
- Model performance has been evaluated internally using holdout testing and, for regression, five-fold cross-validation.
- External validation on independent household data has not yet been conducted.
- Classification categories are based on the dataset median rather than an official risk threshold.
- Clustering produces weakly separated groups, as indicated by its silhouette score.
- Predictions should be interpreted as model estimates, not direct measurements or causal conclusions.

---

## 10. Future Improvements

- Improve cluster separation and evaluate alternative clustering methods.
- Conduct external validation using additional household datasets.
- Improve dashboard accessibility and input explanations.
- Add more detailed household profile visualizations.
- Expand model evaluation and reporting.
- Improve interpretability through feature importance and explainable AI techniques.

---

## 11. Project Information

**Project:** FreshTrack2
**Project Members:** Nada Taufik Shahbal and Laraib Arshad
**Domain:** Machine Learning / Data Science  
**Application:** Household Food Waste Analysis  
**Development Language:** Python  
**Interface:** Streamlit

---

*FreshTrack2 — Understand food waste. Discover patterns. Build a fresher future.*