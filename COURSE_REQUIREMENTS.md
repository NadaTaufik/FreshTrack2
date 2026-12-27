# FreshTrack2 — Course Requirements

This document explains how the FreshTrack2 project addresses the requirements of the Machine Learning / Data Science course.

## 1. Problem Context

**Problem:** Household food-waste patterns can vary depending on demographic and economic characteristics. Analyzing these patterns can help make household food-waste data easier to understand.

**Project solution:** FreshTrack2 is an interactive machine learning application that analyzes household food-waste data through prediction, classification, and clustering.

**Intended users:**
- Students and researchers interested in household food-waste analysis.
- People interested in exploring household food-waste patterns.
- Users who want to examine estimates and household profiles.

**Project objectives:**
- Estimate annual food waste per person.
- Classify households into relative Low and High categories.
- Discover household profiles using clustering.
- Present the results through an interactive application.

## 2. Data

**Main data source:** Existing household research dataset.

| Item | Description |
|---|---|
| Dataset size | 215 household records |
| Original format | Excel |
| Processed format | CSV |
| Target variable | `Total_FW_perkap_thn_bobot_ART` |
| Target unit | kg/person/year |
| Input features | 9 demographic and economic characteristics |

**Data preprocessing:**
- Dataset inspection and cleaning.
- Duplicate and missing-value checks.
- Removal of constant columns.
- Feature selection.
- Median imputation for numerical variables.
- Most-frequent imputation for categorical variables.
- One-hot encoding for categorical features.
- Standardization for K-Means clustering.

**Data splitting:**

For supervised learning, the dataset was divided into:
- 80% training data.
- 20% testing data.

The regression model also uses five-fold cross-validation.

Supplementary data collected from approximately 10 households is maintained separately and is not included in the current model training.

## 3. Methods and Algorithms

FreshTrack2 implements three machine learning approaches.

| Approach | Algorithm | Purpose |
|---|---|---|
| Supervised Learning | Random Forest Regressor | Estimate annual food waste |
| Supervised Learning | Random Forest Classifier | Predict relative Low or High categories |
| Unsupervised Learning | K-Means | Discover household profiles |

**Regression:** Predicts a continuous numerical value representing annual food waste per person.

**Classification:** Assigns households to relative Low or High categories using the dataset median of 69.1 kg/person/year.

**Clustering:** Groups households based on similarities in demographic and economic characteristics without using the food-waste target to form clusters.

Other algorithms mentioned in the course, such as Naive Bayes and SVM, were not implemented in this project.

## 4. Model Evaluation

The models were evaluated using metrics appropriate to each machine learning task.

### Regression

| Metric | Result |
|---|---:|
| MAE | 5.24 |
| MSE | 44.70 |
| RMSE | 6.69 |
| R² | 0.9081 |

Five-fold cross-validation:
- Mean MAE: 5.49
- Mean R²: 0.9099

### Classification

| Metric | Result |
|---|---:|
| Accuracy | 86.05% |
| Precision | Approximately 0.86 |
| Recall | Approximately 0.86 |
| F1-score | Approximately 0.86 |

Confusion matrix:

| | Predicted Low | Predicted High |
|---|---:|---:|
| Actual Low | 18 | 3 |
| Actual High | 3 | 19 |

### Clustering

| Metric | Result |
|---|---:|
| Number of clusters | 2 |
| Silhouette score | 0.1752 |

The silhouette score indicates weak cluster separation. Therefore, the clusters are interpreted as exploratory household profiles.

## 5. Visualization

Visualizations are used to communicate the data and model results.

The project includes:
- Annual food-waste distribution.
- Actual versus predicted regression results.
- Regression error visualization.
- Classification confusion matrix.
- Cluster-size visualization.
- Household characteristics by cluster.
- Regional distribution across clusters.

These visualizations are available in the `reports/figures/` directory.

## 6. Application

The trained machine learning models are integrated into a Streamlit application.

The application contains four pages:

1. **Overview** — dataset information, statistics, and food-waste distribution.
2. **Food Waste Prediction** — estimates annual food waste from household inputs.
3. **Household Classification** — predicts relative Low or High categories.
4. **Cluster Analysis** — explores household groups and their characteristics.

## 7. Project Limitations

- The main dataset contains 215 household records.
- Model results are based on internal validation and have not been independently validated using an external dataset.
- Classification categories are relative to the dataset median, not official risk categories.
- Clustering has weak separation.
- The models identify patterns and associations, not causal relationships.
- Predictions are estimates, not direct measurements.

---

**Project Members:** Nada Taufik Shahbal and Laraib Arshad

**Project:** FreshTrack2 — Household Food Waste Analytics