"""Model training with MLflow, K-Fold CV, and Optuna tuning."""

import mlflow
import mlflow.sklearn
import mlflow.catboost
import yaml
import optuna
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor

from training.config import (
    MLFLOW_TRACKING_URI,
    EXPERIMENT_NAME,
    RANDOM_STATE,
    TRAIN_FEATURES_PATH,
    TEST_FEATURES_PATH,
)
from training.data_loader import create_preprocessor, detect_column_types

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_FOLDS = 5


def get_dataset_version():
    """Get dataset version from DVC files."""
    train_dvc_path = str(TRAIN_FEATURES_PATH) + ".dvc"
    version_info = {}
    try:
        with open(train_dvc_path) as f:
            train_dvc = yaml.safe_load(f)
            version_info["train_md5"] = train_dvc["outs"][0]["md5"][:8]
            version_info["train_file"] = TRAIN_FEATURES_PATH.name
    except (FileNotFoundError, KeyError):
        version_info["train_md5"] = "unknown"
        version_info["train_file"] = TRAIN_FEATURES_PATH.name
    version_info["dataset_version"] = f"{TRAIN_FEATURES_PATH.stem}"
    return version_info


def setup_mlflow():
    """Configure MLflow tracking."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_dataset_info():
    """Log dataset version information to MLflow."""
    version_info = get_dataset_version()
    mlflow.log_param("dataset_version", version_info["dataset_version"])
    mlflow.log_param("train_file", version_info["train_file"])


def cv_rmse(model, X, y, cv=N_FOLDS):
    """Calculate cross-validated RMSE."""
    kfold = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=kfold, scoring="neg_root_mean_squared_error")
    return -scores.mean(), scores.std()


def train_linear_regression(X_train, y_train, X_val, y_val):
    """Train Linear Regression with K-Fold CV."""
    setup_mlflow()
    preprocessor = create_preprocessor(X_train)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    with mlflow.start_run(run_name="linear_regression"):
        log_dataset_info()
        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("n_folds", N_FOLDS)

        # K-Fold CV on training data
        cv_mean, cv_std = cv_rmse(pipeline, X_train, y_train)

        # Fit on full training data
        pipeline.fit(X_train, y_train)

        # Validation RMSE
        y_pred_val = pipeline.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

        mlflow.log_metric("cv_rmse_mean", cv_mean)
        mlflow.log_metric("cv_rmse_std", cv_std)
        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.sklearn.log_model(pipeline, "model")

        print(f"\nLinearRegression | CV RMSE: {cv_mean:.4f} (+/- {cv_std:.4f}) | Val RMSE: {val_rmse:.4f}")

    return pipeline, val_rmse, preprocessor


def train_lasso_with_optuna(X_train, y_train, X_val, y_val, n_trials=30):
    """Train Lasso with Optuna tuning and K-Fold CV."""
    setup_mlflow()
    preprocessor = create_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        alpha = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
        model = Lasso(alpha=alpha, random_state=RANDOM_STATE, max_iter=10000)
        scores = cross_val_score(model, X_train_t, y_train, cv=kfold, scoring="neg_root_mean_squared_error")
        return -scores.mean()

    print(f"\nTuning Lasso with {n_trials} Optuna trials...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_alpha = study.best_params["alpha"]
    print(f"Best alpha: {best_alpha:.6f} | Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="lasso_tuned"):
        log_dataset_info()
        mlflow.log_param("model_type", "Lasso")
        mlflow.log_param("alpha", best_alpha)
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)

        model = Lasso(alpha=best_alpha, random_state=RANDOM_STATE, max_iter=10000)
        model.fit(X_train_t, y_train)

        y_pred_val = model.predict(X_val_t)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.sklearn.log_model(model, "model")

        print(f"Lasso | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f}")

    # Create full pipeline for prediction
    full_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("regressor", Lasso(alpha=best_alpha, random_state=RANDOM_STATE, max_iter=10000))
    ])
    full_pipeline.fit(X_train, y_train)

    return full_pipeline, val_rmse, preprocessor


def train_catboost_with_optuna(X_train, y_train, X_val, y_val, n_trials=30):
    """Train CatBoost with Optuna tuning and K-Fold CV."""
    setup_mlflow()
    _, categorical_cols = detect_column_types(X_train)
    cat_features = [X_train.columns.get_loc(col) for col in categorical_cols]

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
            "random_seed": RANDOM_STATE,
            "verbose": False,
        }

        rmse_scores = []
        for train_idx, val_idx in kfold.split(X_train):
            X_tr, X_vl = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = CatBoostRegressor(**params)
            model.fit(X_tr, y_tr, cat_features=cat_features, eval_set=(X_vl, y_vl), early_stopping_rounds=50, verbose=False)
            y_pred = model.predict(X_vl)
            rmse_scores.append(np.sqrt(mean_squared_error(y_vl, y_pred)))

        return np.mean(rmse_scores)

    print(f"\nTuning CatBoost with {n_trials} Optuna trials...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print(f"Best params: {best_params}")
    print(f"Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="catboost_tuned"):
        log_dataset_info()
        mlflow.log_param("model_type", "CatBoost")
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)
        for k, v in best_params.items():
            mlflow.log_param(k, v)

        best_params["random_seed"] = RANDOM_STATE
        best_params["verbose"] = 100

        model = CatBoostRegressor(**best_params)
        model.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_val, y_val), early_stopping_rounds=50)

        y_pred_val = model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.catboost.log_model(model, "model")

        print(f"\nCatBoost | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f}")

    return model, val_rmse, cat_features


def train_all_models(X_train, y_train, X_val, y_val, n_trials=30):
    """Train all models and return results."""
    results = {}

    print("\n" + "=" * 60)
    print("TRAINING MODELS WITH K-FOLD CV AND OPTUNA")
    print("=" * 60)

    # Linear Regression
    lr_model, lr_rmse, lr_prep = train_linear_regression(X_train, y_train, X_val, y_val)
    results["linear_regression"] = {"model": lr_model, "rmse": lr_rmse, "preprocessor": lr_prep}

    # Lasso with Optuna
    lasso_model, lasso_rmse, lasso_prep = train_lasso_with_optuna(X_train, y_train, X_val, y_val, n_trials)
    results["lasso"] = {"model": lasso_model, "rmse": lasso_rmse, "preprocessor": lasso_prep}

    # CatBoost with Optuna
    cat_model, cat_rmse, cat_features = train_catboost_with_optuna(X_train, y_train, X_val, y_val, n_trials)
    results["catboost"] = {"model": cat_model, "rmse": cat_rmse, "cat_features": cat_features}

    # Summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (Validation RMSE)")
    print("=" * 60)
    sorted_results = sorted(results.items(), key=lambda x: x[1]["rmse"])
    for name, data in sorted_results:
        print(f"  {name:20s}: RMSE = {data['rmse']:.4f}")
    print("=" * 60)

    best_name = sorted_results[0][0]
    print(f"\nBest model: {best_name} (RMSE: {sorted_results[0][1]['rmse']:.4f})")

    return results, best_name
