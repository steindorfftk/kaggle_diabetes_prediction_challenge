import joblib
import optuna
import mlflow
import mlflow.lightgbm
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split


# ============================================================
# 1. Load full training data (PRE-SAVED)
# ============================================================

X_full = joblib.load("01_X_train.pkl")   # this is the full X
y_full = joblib.load("01_y_train.pkl")   # this is the full y

print("Loaded from dump:")
print("X_full shape:", X_full.shape)
print("y_full shape:", y_full.shape)


# ============================================================
# 2. Train/Validation split
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X_full,
    y_full,
    test_size=0.2,
    random_state=42,
    stratify=y_full
)

print("\nSplit complete:")
print("X_train:", X_train.shape, "X_val:", X_val.shape)


# ============================================================
# 3. Compute imbalance ratio
# ============================================================

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = pos / neg

print("\nImbalance ratio:")
print("neg:", neg, "pos:", pos, "scale_pos_weight:", scale)


# ============================================================
# 4. MLflow experiment
# ============================================================

mlflow.set_experiment("LightGBM_Optuna_FromDump")


# ============================================================
# 5. Optuna Objective (with MLflow logging)
# ============================================================

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 3000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "num_leaves": trial.suggest_int("num_leaves", 15, 150),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "scale_pos_weight": scale,
        "random_state": 42,
        "n_jobs": 14,
        "early_stopping_rounds": 200,
        "verbosity": -1
    }

    with mlflow.start_run():

        mlflow.log_params(params)

        model = LGBMClassifier(**params)

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc"
        )

        proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, proba)

        mlflow.log_metric("val_auc", auc)
        mlflow.lightgbm.log_model(model, "trial_model")

        return auc


# ============================================================
# 6. Run Optuna
# ============================================================

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)

print("\nBest Trial Params:")
print(study.best_trial.params)


# ============================================================
# 7. Train final model using best Optuna params
# ============================================================

best_params = study.best_trial.params

best_params.update({
    "scale_pos_weight": scale,
    "random_state": 42,
    "n_jobs": 14,
    "early_stopping_rounds": 200,
    "verbosity": -1
})

final_model = LGBMClassifier(**best_params)

with mlflow.start_run(run_name="Final_Model"):

    mlflow.log_params(best_params)

    final_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc"
    )

    proba = final_model.predict_proba(X_val)[:, 1]
    preds = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_val, proba)

    mlflow.log_metric("final_auc", auc)
    mlflow.lightgbm.log_model(final_model, "final_model")


print("\nFINAL AUC:", auc)
print("\nFinal Classification Report:\n", classification_report(y_val, preds))

