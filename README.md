# Problem

Predict the probability that a patient will be diagnosed with diabetes using tabular clinical and lifestyle data.
Evaluation metric: ROC AUC

# Submission 01 — Feature Engineering Approach

(01_Submission.ipynb)

## Methodology

Verified that feature distributions were consistent between training and test sets to reduce dataset shift risk.

Optimized memory usage by downcasting data types.

Performed domain-driven feature engineering.

Split training data into train and validation sets.

Addressed class imbalance using appropriate weighting.

Applied Optuna to tune model hyperparameters.

Trained a final 5-fold cross-validated model to generate test predictions.

## Result

ROC AUC: 0.69736

# Submission 02 — Feature Selection Without Feature Engineering

(02_Submission.ipynb and auxiliary scripts)

## Methodology

Performed Optuna hyperparameter optimization on raw features
(02_optuna_lgbm.py).

Trained an initial LightGBM model using optimal hyperparameters to identify important features via SHAP values
(03_train_and_shap.py).

Conducted recursive feature elimination, iteratively removing the least important features while monitoring ROC AUC
(04_feature_selection.py).

Dropped the five least informative features to build a more compact and interpretable model.

Trained a final 5-fold cross-validated model to generate predictions on the test set.

## Result

ROC AUC: 0.69827

Performance Context

Best competition score: 0.70815

Gap to top score: ~0.01 ROC AUC

Both approaches achieved competitive performance while prioritizing model interpretability and biological plausibility.

# Feature Importance & Biological Interpretability

A key strength of this project is that the most influential features align well with established medical knowledge about diabetes.

1️⃣ Physical Activity (minutes per week)

Regular physical activity improves insulin sensitivity, increases glucose uptake by muscles, and reduces insulin resistance.
Low physical activity is a well-known risk factor for Type 2 diabetes, making this feature a strong and biologically meaningful predictor.

2️⃣ Family History of Diabetes

Type 1 diabetes has a strong genetic and autoimmune component, where family history significantly increases risk.

Type 2 diabetes is also highly heritable, with shared genetic predisposition and lifestyle patterns within families.

This makes family history a robust predictor across both diabetes types.

3️⃣ Age

The risk of Type 2 diabetes increases with age due to progressive insulin resistance and reduced pancreatic beta-cell function.

Older age also reflects cumulative exposure to lifestyle and metabolic risk factors.

4️⃣ Body Mass Index (BMI)

Elevated BMI is strongly associated with insulin resistance, chronic inflammation, and metabolic dysfunction.
BMI is one of the most consistent and powerful predictors of Type 2 diabetes in epidemiological studies.

# Key Takeaways

For this particular problem, feature selection alone achieved similar performance to explicit feature engineering.

SHAP-based interpretability confirmed that the model relied on clinically meaningful variables, increasing trustworthiness.
