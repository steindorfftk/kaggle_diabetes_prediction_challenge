# ============================================================
# LightGBM Training + SHAP Analysis Script (Verbose)
# ============================================================

import joblib
import shap
import numpy as np
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
import os

# ============================================================
# 0. Setup
# ============================================================
print("\n===== STARTING SCRIPT =====")

SAVE_DIR = "model_outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Created output directory: {SAVE_DIR}")

# ============================================================
# 1. Load full dataset
# ============================================================
print("\n===== LOADING TRAINING DATA =====")
X_full = joblib.load("01_X_train.pkl")
y_full = joblib.load("01_y_train.pkl")

print("Loaded from dump:")
print("X_full shape:", X_full.shape)
print("y_full shape:", y_full.shape)

# ============================================================
# 2. Train / Validation Split
# ============================================================
print("\n===== SPLITTING DATA =====")
X_train, X_val, y_train, y_val = train_test_split(
    X_full,
    y_full,
    test_size=0.2,
    random_state=42,
    stratify=y_full
)

print("Split complete:")
print("X_train:", X_train.shape, "X_val:", X_val.shape)

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = pos / neg

print("\nImbalance ratio:")
print("neg:", neg, "pos:", pos, "scale_pos_weight:", scale_pos_weight)

# ============================================================
# 3. Model Parameters
# ============================================================
print("\n===== INITIALIZING MODEL =====")

updated_params_lgb = {
    "n_estimators": 2415,
    "learning_rate": 0.013794982939156118,
    "max_depth": 11,
    "num_leaves": 120,
    "subsample": 0.6250714674349205,
    "colsample_bytree": 0.3185943387794047,
    "min_child_samples": 189,
    "reg_lambda": 0.01362293593067933,
    "scale_pos_weight": scale_pos_weight,
    "random_state": 42,
    "n_jobs": 14,
    "early_stopping_rounds": 200,
    "verbosity": -1
}

lgb_updated = LGBMClassifier(**updated_params_lgb)

# ============================================================
# 4. Train Model
# ============================================================
print("\n===== TRAINING MODEL =====")

lgb_updated.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="auc"
)

# ============================================================
# 5. Evaluation
# ============================================================
print("\n===== EVALUATING MODEL =====")

lgb_val_proba = lgb_updated.predict_proba(X_val)[:, 1]
lgb_val_pred = (lgb_val_proba >= 0.5).astype(int)

auc = roc_auc_score(y_val, lgb_val_proba)
print(f"\nLGBM ROC-AUC: {auc:.5f}")

print("\nClassification Report:")
print(classification_report(y_val, lgb_val_pred))

# Save model
joblib.dump(lgb_updated, f"{SAVE_DIR}/lgb_model.pkl")
print(f"Model saved to {SAVE_DIR}/lgb_model.pkl")

# ============================================================
# 6. SHAP Analysis
# ============================================================
print("\n===== COMPUTING SHAP VALUES =====")

explainer = shap.TreeExplainer(lgb_updated)
shap_values = explainer.shap_values(X_train)
expected_value = explainer.expected_value

# Save SHAP values
joblib.dump(shap_values, f"{SAVE_DIR}/shap_values.pkl")
joblib.dump(expected_value, f"{SAVE_DIR}/shap_expected_value.pkl")

print("SHAP values saved.")
print(f"Saved to: {SAVE_DIR}/shap_values.pkl")
print(f"Saved expected value: {SAVE_DIR}/shap_expected_value.pkl")

# ============================================================
# 7. SHAP Interaction Values
# ============================================================
print("\n===== COMPUTING SHAP INTERACTION VALUES (may take time) =====")

shap_interactions = explainer.shap_interaction_values(X_train)

# save interaction values
joblib.dump(shap_interactions, f"{SAVE_DIR}/shap_interactions.pkl")
print(f"SHAP interaction values saved to: {SAVE_DIR}/shap_interactions.pkl")

# ============================================================
# 8. Generate SHAP Plots
# ============================================================
print("\n===== GENERATING SHAP PLOTS =====")

# Summary Plot (Beeswarm)
plt.figure()
shap.summary_plot(shap_values, X_train, show=False)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/shap_summary_beeswarm.png")
plt.close()
print("Saved: shap_summary_beeswarm.png")

# Bar summary
plt.figure()
shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/shap_summary_bar.png")
plt.close()
print("Saved: shap_summary_bar.png")

# Dependence plots for top features
important_features = np.argsort(np.mean(np.abs(shap_values), axis=0))[::-1][:5]
feature_names = X_train.columns

print("\nTop 5 features:", [feature_names[i] for i in important_features])

for i in important_features:
    fname = feature_names[i]
    plt.figure()
    shap.dependence_plot(i, shap_values, X_train, show=False)
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/dependence_{fname}.png")
    plt.close()
    print(f"Saved dependence plot for {fname}")

print("\n===== SCRIPT COMPLETE =====")

