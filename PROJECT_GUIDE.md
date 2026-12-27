# FreshTrack2 — Project Guide

**Project Members:** Nada Taufik Shahbal and Laraib Arshad
**Project Type:** Machine Learning / Data Science
**Application:** Household Food Waste Analytics
**Language:** Python

---

## 1. What is FreshTrack2?

FreshTrack2 is a machine learning application that analyzes household food waste using household demographic and economic information.

The application helps users:

- Estimate annual household food waste.
- Classify households into relatively low or high food-waste categories.
- Discover household profiles using clustering.
- Explore food-waste patterns through visualizations.

## 2. Tools and Technologies

| Tool           | How we used it                            |
| -------------- | ----------------------------------------- |
| Python         | Main programming language                 |
| VS Code        | Writing and running code                  |
| Pandas         | Loading and manipulating data             |
| NumPy          | Numerical operations                      |
| Scikit-learn   | Building and evaluating ML models         |
| Matplotlib     | Creating visualizations                   |
| Seaborn        | Statistical visualization                 |
| Streamlit      | Building the interactive web application  |
| OpenPyXL       | Reading Excel datasets                    |
| Git and GitHub | Version control and project collaboration |

## 3. Dataset

- Main dataset: 215 household records.
- Format: Excel, processed into CSV.
- Target variable: `Total_FW_perkap_thn_bobot_ART`.
- Target unit: kg/person/year.
- Supplementary household data: collected separately from approximately 10 households.

**Important:** The 215 records are the main research dataset used for model development. The supplementary household data is separate and is not automatically included in model training.

## 4. Data Preprocessing

We prepared the dataset before training the models.

| Step               | What we did                                                                    |
| ------------------ | ------------------------------------------------------------------------------ |
| Data inspection    | Checked columns, data types, and values                                        |
| Duplicate checking | Checked and removed duplicate records                                          |
| Missing values     | Identified missing values                                                      |
| Constant columns   | Removed columns with no variation                                              |
| Target selection   | Selected the annual food-waste variable                                        |
| Feature selection  | Selected 9 household characteristics                                           |
| Encoding           | Converted categorical variables into model-readable features                   |
| Imputation         | Used median for numerical and most frequent value for categorical missing data |
| Scaling            | Standardized features for K-Means clustering                                   |

We kept the household ID for identification but excluded it from model training.

## 5. Machine Learning Models

We implemented three machine learning approaches.

### A. Regression — Random Forest Regressor

**Purpose:** Estimate annual food waste in kg/person/year.

- Input: 9 household characteristics.
- Output: Estimated annual food waste.
- Algorithm: Random Forest Regression.
- Evaluation: MAE, MSE, RMSE, and R².

Results:

- MAE: 5.24
- MSE: 44.70
- RMSE: 6.69
- R²: 0.9081

### B. Classification — Random Forest Classifier

**Purpose:** Classify households into Low or High food-waste categories.

- Input: 9 household characteristics.
- Output: Low or High.
- Algorithm: Random Forest Classification.
- Threshold: Dataset median of 69.1 kg/person/year.
- Evaluation: Accuracy, precision, recall, F1-score, and confusion matrix.

Result:

- Accuracy: 86.05%.

The categories are relative to the dataset median, not official food-waste risk levels.

### C. Clustering — K-Means

**Purpose:** Discover household profiles based on similarities in demographic and economic characteristics.

- Algorithm: K-Means clustering.
- Number of clusters: 2.
- Features: Household characteristics.
- Scaling: StandardScaler.
- Evaluation: Silhouette score.

Result:

- Cluster 0: 120 households (55.8%).
- Cluster 1: 95 households (44.2%).
- Silhouette score: 0.1752.

Interpretation:

- Cluster 0 generally contains larger and younger households with lower average income and expenditure.
- Cluster 1 generally contains smaller and older households with higher average income and expenditure.

The clusters have nearly identical average food waste. The silhouette score indicates weak separation, so these profiles are exploratory.

## 6. Train/Test Split and Model Evaluation

For supervised learning:

- Training data: 80%.
- Testing data: 20%.
- Random state: 42.

The training data is used to fit the models. The testing data evaluates how well the models perform on records they did not train on.

For regression, we also used five-fold cross-validation:

- Mean MAE: 5.49.
- Mean R²: 0.9099.

For classification, we used a confusion matrix to examine correct and incorrect predictions.

## 7. Streamlit Application

The application has four main pages:

1. **Overview:** Displays dataset statistics, model performance, and food-waste distribution.
2. **Food Waste Prediction:** Accepts household information and estimates annual food waste.
3. **Household Classification:** Predicts whether a household belongs to the Low or High category.
4. **Cluster Analysis:** Displays household clusters, their characteristics, and visualizations.

The Streamlit application connects the user interface to the trained machine learning models.

## 8. Course Topics Applied

| Course topic          | How it appears in FreshTrack2                                             |
| --------------------- | ------------------------------------------------------------------------- |
| Python programming    | Writing preprocessing, training, and application scripts                  |
| Data representation   | Working with rows, columns, variables, and numerical values               |
| Statistics            | Mean, median, standard deviation, and data distribution                   |
| Data preprocessing    | Missing-value handling, encoding, and scaling                             |
| Linear algebra        | Numerical feature representation and distance-based clustering            |
| Probability           | Understanding classification predictions and model evaluation             |
| Supervised learning   | Regression and classification using labeled data                          |
| Regression            | Estimating annual food waste                                              |
| Classification        | Predicting Low or High categories                                         |
| Unsupervised learning | Discovering household groups using K-Means                                |
| Model evaluation      | MAE, MSE, RMSE, R², accuracy, precision, recall, F1, and silhouette score |
| Data visualization    | Charts and graphs for interpreting results                                |

**Note:** These are the concepts directly connected to our implementation. We did not implement every algorithm covered in the course, such as Naive Bayes or gradient descent.

## 9. Important Limitations

- The main dataset contains only 215 households.
- Predictions are estimates, not actual measurements.
- Classification categories are based on the dataset median.
- Clustering has weak separation and should be interpreted as exploratory.
- Results are not proof of causal relationships.
- Model performance has not been independently validated on a separate external dataset.

## 10. Project Structure

- `app/` — Streamlit application.
- `ml/` — Machine learning training and visualization scripts.
- `research/` — Data inspection and feature analysis.
- `data/` — Raw and processed datasets.
- `models/` — Trained machine learning models.
- `reports/` — Evaluation results and visualizations.
- `requirements.txt` — Python dependencies.
- `README.md` — Project introduction and setup instructions.

## 11. Final Project Outcome

FreshTrack2 combines data preprocessing, supervised learning, unsupervised learning, model evaluation, visualization, and interactive application development.

The final result is an interactive household food-waste analytics application developed by Nada Taufik Shahbal and Lara.

**Main objective:** Turn household data into understandable predictions, classifications, and household profiles.
