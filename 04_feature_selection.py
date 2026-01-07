# ============================================================
# Recursive Feature Elimination via Ensemble Performance
# (Efficient, no wasted rounds)
# ============================================================

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. Load data
# ============================================================
print("\n===== LOADING DATA =====")

X_full = joblib.load("01_X_train.pkl")
X_full = X_full.iloc[:, :24]   # keep your existing slice
y_full = joblib.load("01_y_train.pkl")

print("Original X shape:", X_full.shape)

# ============================================================
# 2. Feature importance order (LEAST → MOST important)
# ============================================================
feature_importance_order = [
    "smoking_status",
    "gender",
    "alcohol_consumption_per_week",
    "income_level",
    "gender_whr_interaction",
    "metabolic_syndrome_count",
    "cardiovascular_history",
    "ethnicity",
    "gender_bmi_interaction",
    "bmi_category",
    "smoking_ldl_interaction",
    "employment_status",
    "pulse_pressure",
    "smoking_bp_interaction",
    "education_level",
    "smoking_tg_interaction",
    "mean_arterial_pressure",
    "sleep_deficit",
    "chol_hdl_ratio",
    "non_hdl_cholesterol",
    "alcohol_bp_interaction",
    "income_diet_interaction",
    "diastolic_bp",
    "screen_time_hours_per_day",
    "log_ldl",
    "ldl_hdl_ratio",
    "hdl_cholesterol",
    "log_total_cholesterol",
    "sleep_hours_per_day",
    "hypertension_history",
    "atherogenic_index_plasma",
    "cholesterol_total",
    "systolic_bp",
    "waist_to_hip_ratio",
    "central_obesity_index",
    "ldl_cholesterol",
    "tg_hdl_ratio",
    "log_triglycerides",
    "heart_rate",
    "bmi",
    "diet_score",
    "triglycerides",
    "sedentary_ratio",
    "cv_risk_load",
    "sleep_activity_interaction",
    "comorbidity_count",
    "age",
    "family_history_diabetes",
    "physical_activity_minutes_per_week"
]

# 🔹 KEEP ONLY FEATURES THAT ACTUALLY EXIST
feature_importance_order = [
    f for f in feature_importance_order if f in X_full.columns
]

print(f"Usable removable features: {len(feature_importance_order)}")

# ============================================================
# 3. Train / Validation split (fixed across rounds)
# ============================================================
X_train_full, X_val_full, y_train, y_val = train_test_split(
    X_full,
    y_full,
    test_size=0.2,
    random_state=42,
    stratify=y_full
)

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = pos / neg

# ============================================================
# 4. Model factory
# ============================================================
def build_ensemble(scale_pos_weight):

    lgb_model = LGBMClassifier(
        n_estimators=2415,
        learning_rate=0.013794982939156118,
        max_depth=11,
        num_leaves=120,
        subsample=0.6250714674349205,
        colsample_bytree=0.3185943387794047,
        min_child_samples=189,
        reg_lambda=0.01362293593067933,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=12,
        verbosity=-1
    )

    cat_model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.02,
        depth=8,
        l2_leaf_reg=3.0,
        scale_pos_weight=scale_pos_weight,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        thread_count=12,
        verbose=False
    )

    return VotingClassifier(
        estimators=[
            ("lgb", lgb_model),
            ("cat", cat_model)
        ],
        voting="soft"
    )

# ============================================================
# 5. Recursive elimination loop (NO wasted rounds)
# ============================================================
print("\n===== STARTING FEATURE ELIMINATION =====")

results = []

current_features = list(X_full.columns)
round_idx = 0
last_removed = None

while True:

    # ---- Train & evaluate
    X_train = X_train_full[current_features]
    X_val = X_val_full[current_features]

    model = build_ensemble(scale_pos_weight)
    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, val_proba)

    results.append({
        "round": round_idx,
        "n_features": len(current_features),
        "auc": round(auc, 5),
        "removed_feature": last_removed,
        "features_used": ",".join(current_features)
    })

    print(
        f"Round {round_idx:02d} | "
        f"Features: {len(current_features):02d} | "
        f"ROC-AUC: {auc:.5f} | "
        f"Removed: {last_removed}"
    )

    # ---- Stop when only one feature remains
    if len(current_features) == 1:
        break

    # ---- Remove next least-important feature (guaranteed to exist)
    last_removed = feature_importance_order.pop(0)
    current_features.remove(last_removed)

    round_idx += 1

# ============================================================
# 6. Save results
# ============================================================
results_df = pd.DataFrame(results)
results_df.to_csv("ensemble_recursive_feature_elimination_auc.csv", index=False)

print("\n===== DONE =====")
print("Saved to: ensemble_recursive_feature_elimination_auc.csv")

