"""Model training with MLflow, K-Fold CV, and Optuna tuning."""

import mlflow
import mlflow.sklearn
import mlflow.catboost
import yaml
import optuna
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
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


def predict_catboost_ensemble(models, X):
    """Average predictions from multiple CatBoost models."""
    preds = [m.predict(X) for m in models]
    return np.mean(preds, axis=0)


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


def train_linear_regression(X_train, y_train, X_val, y_val, X_full=None, y_full=None):
    """Train Linear Regression with K-Fold CV, then retrain on full data."""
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

        # Retrain on full data (train + val) if provided
        if X_full is not None and y_full is not None:
            print("Retraining on full data (train + val)...")
            full_preprocessor = create_preprocessor(X_full)
            final_pipeline = Pipeline([
                ("preprocessor", full_preprocessor),
                ("regressor", LinearRegression())
            ])
            final_pipeline.fit(X_full, y_full)
            mlflow.log_param("retrained_on_full_data", True)
            mlflow.sklearn.log_model(final_pipeline, "model")
            print(f"\nLinearRegression | CV RMSE: {cv_mean:.4f} (+/- {cv_std:.4f}) | Val RMSE: {val_rmse:.4f} | Retrained on full data")
            return final_pipeline, val_rmse, full_preprocessor
        else:
            mlflow.sklearn.log_model(pipeline, "model")
            print(f"\nLinearRegression | CV RMSE: {cv_mean:.4f} (+/- {cv_std:.4f}) | Val RMSE: {val_rmse:.4f}")

    return pipeline, val_rmse, preprocessor


def train_lasso_with_optuna(X_train, y_train, X_val, y_val, n_trials=30, X_full=None, y_full=None):
    """Train Lasso with Optuna tuning and K-Fold CV, then retrain on full data."""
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

        # Retrain on full data (train + val) if provided
        if X_full is not None and y_full is not None:
            print("Retraining on full data (train + val)...")
            full_pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_full)),
                ("regressor", Lasso(alpha=best_alpha, random_state=RANDOM_STATE, max_iter=10000))
            ])
            full_pipeline.fit(X_full, y_full)
            mlflow.log_param("retrained_on_full_data", True)
            mlflow.sklearn.log_model(full_pipeline, "model")
            print(f"Lasso | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f} | Retrained on full data")
            return full_pipeline, val_rmse, preprocessor
        else:
            # Create full pipeline for prediction
            full_pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("regressor", Lasso(alpha=best_alpha, random_state=RANDOM_STATE, max_iter=10000))
            ])
            full_pipeline.fit(X_train, y_train)
            mlflow.sklearn.log_model(model, "model")
            print(f"Lasso | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f}")

    return full_pipeline, val_rmse, preprocessor


def train_polynomial_regression_with_optuna(X_train, y_train, X_val, y_val, n_trials=30, X_full=None, y_full=None):
    """Train Polynomial Regression with Optuna tuning for degree and Ridge alpha."""
    setup_mlflow()
    preprocessor = create_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        degree = trial.suggest_int("degree", 2, 3)
        alpha = trial.suggest_float("alpha", 1e-4, 100.0, log=True)

        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_poly = poly.fit_transform(X_train_t)

        model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_poly, y_train, cv=kfold, scoring="neg_root_mean_squared_error")
        return -scores.mean()

    print(f"\nTuning Polynomial Regression with {n_trials} Optuna trials...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_degree = study.best_params["degree"]
    best_alpha = study.best_params["alpha"]
    print(f"Best degree: {best_degree} | Best alpha: {best_alpha:.6f} | Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="polynomial_regression_tuned"):
        log_dataset_info()
        mlflow.log_param("model_type", "PolynomialRegression")
        mlflow.log_param("degree", best_degree)
        mlflow.log_param("alpha", best_alpha)
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)

        # Create polynomial features
        poly = PolynomialFeatures(degree=best_degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train_t)
        X_val_poly = poly.transform(X_val_t)

        model = Ridge(alpha=best_alpha, random_state=RANDOM_STATE)
        model.fit(X_train_poly, y_train)

        y_pred_val = model.predict(X_val_poly)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)

        # Retrain on full data (train + val) if provided
        if X_full is not None and y_full is not None:
            print("Retraining on full data (train + val)...")
            full_preprocessor = create_preprocessor(X_full)
            full_pipeline = Pipeline([
                ("preprocessor", full_preprocessor),
                ("polynomial", PolynomialFeatures(degree=best_degree, include_bias=False)),
                ("regressor", Ridge(alpha=best_alpha, random_state=RANDOM_STATE))
            ])
            full_pipeline.fit(X_full, y_full)
            mlflow.log_param("retrained_on_full_data", True)
            mlflow.sklearn.log_model(full_pipeline, "model")
            print(f"PolynomialRegression | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f} | Retrained on full data")
            return full_pipeline, val_rmse, preprocessor
        else:
            # Create full pipeline for prediction
            full_pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("polynomial", PolynomialFeatures(degree=best_degree, include_bias=False)),
                ("regressor", Ridge(alpha=best_alpha, random_state=RANDOM_STATE))
            ])
            full_pipeline.fit(X_train, y_train)
            mlflow.sklearn.log_model(full_pipeline, "model")
            print(f"PolynomialRegression | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f}")

    return full_pipeline, val_rmse, preprocessor


def train_catboost_with_optuna(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=30,
    X_full=None,
    y_full=None,
    seeds=(42, 2023, 777),
    use_gpu=True,
):
    """Improved CatBoost training with Optuna + CV + multi-seed ensembling.

    Args:
        use_gpu: If True, use GPU for training (L4 GPU compatible).
    """

    setup_mlflow()
    task_type = "GPU" if use_gpu else "CPU"
    print(f"CatBoost task_type: {task_type}")
    _, categorical_cols = detect_column_types(X_train)
    cat_features = [X_train.columns.get_loc(col) for col in categorical_cols]

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        learning_rate = trial.suggest_float(
            "learning_rate", 0.005, 0.15, log=True
        )

        # Coupled iterations (important)
        if learning_rate < 0.02:
            iterations = trial.suggest_int("iterations", 2000, 5000)
        else:
            iterations = trial.suggest_int("iterations", 500, 2000)

        params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": trial.suggest_int("depth", 6, 10),

            # REGULARIZATION
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 100.0, log=True
            ),
            "min_data_in_leaf": trial.suggest_int(
                "min_data_in_leaf", 1, 50
            ),

            # SUBSAMPLING
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 1.0
            ),

            # TREE STRUCTURE (GPU supports SymmetricTree and Lossguide)
            "grow_policy": trial.suggest_categorical(
                "grow_policy", ["SymmetricTree", "Lossguide"] if use_gpu else ["SymmetricTree", "Depthwise"]
            ),

            # Bootstrap type (Bayesian required for bagging_temperature on GPU)
            "bootstrap_type": "Bayesian",

            # NOISE REGULARIZATION
            "random_strength": trial.suggest_float(
                "random_strength", 0.0, 2.0
            ),

            "loss_function": "RMSE",
            "task_type": task_type,
            "verbose": False,
        }

        # rsm not supported on GPU for non-pairwise modes
        if not use_gpu:
            params["rsm"] = trial.suggest_float("rsm", 0.5, 1.0)

        rmse_scores = []

        for train_idx, val_idx in kfold.split(X_train):
            X_tr, X_vl = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = CatBoostRegressor(
                **params,
                random_seed=RANDOM_STATE,
                devices="0",
            )

            model.fit(
                X_tr,
                y_tr,
                cat_features=cat_features,
                eval_set=(X_vl, y_vl),
                early_stopping_rounds=100,
                verbose=False,
            )

            preds = model.predict(X_vl)
            rmse_scores.append(
                np.sqrt(mean_squared_error(y_vl, preds))
            )

        return np.mean(rmse_scores)

    print(f"\nTuning CatBoost with {n_trials} Optuna trials...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print("Best params:", best_params)
    print(f"Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="catboost_tuned_v2"):
        log_dataset_info()
        mlflow.log_param("model_type", "CatBoost")
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)
        mlflow.log_param("n_seeds", len(seeds))

        for k, v in best_params.items():
            mlflow.log_param(k, v)

        # ---------- MULTI-SEED ENSEMBLE ----------
        models = []
        val_preds = []

        for seed in seeds:
            model = CatBoostRegressor(
                **best_params,
                loss_function="RMSE",
                task_type=task_type,
                devices="0",
                random_seed=seed,
                verbose=False,
            )

            model.fit(
                X_train,
                y_train,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                early_stopping_rounds=100,
                verbose=False,
            )

            models.append(model)
            val_preds.append(model.predict(X_val))

        val_preds = np.mean(val_preds, axis=0)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)

        # ---------- RETRAIN ON FULL DATA ----------
        if X_full is not None and y_full is not None:
            _, cat_cols_full = detect_column_types(X_full)
            cat_features_full = [
                X_full.columns.get_loc(col) for col in cat_cols_full
            ]

            final_models = []
            for seed in seeds:
                final_model = CatBoostRegressor(
                    **best_params,
                    loss_function="RMSE",
                    task_type=task_type,
                    devices="0",
                    random_seed=seed,
                    verbose=False,
                )
                final_model.fit(
                    X_full,
                    y_full,
                    cat_features=cat_features_full,
                    verbose=False,
                )
                final_models.append(final_model)

            mlflow.log_param("retrained_on_full_data", True)
            mlflow.catboost.log_model(final_models[0], "model")

            print(
                f"\nCatBoost ENSEMBLE | CV RMSE: {study.best_value:.4f} "
                f"| Val RMSE: {val_rmse:.4f} | Retrained on full data"
            )

            return final_models, val_rmse, cat_features_full

        print(
            f"\nCatBoost ENSEMBLE | CV RMSE: {study.best_value:.4f} "
            f"| Val RMSE: {val_rmse:.4f}"
        )

        return models, val_rmse, cat_features


def train_all_models(X_train, y_train, X_val, y_val, n_trials=30, retrain_on_full=True):
    """Train all models and return results.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        n_trials: Number of Optuna trials
        retrain_on_full: If True, retrain best hyperparameters on train+val combined
    """
    import pandas as pd

    results = {}

    # Combine train and val for final retraining
    if retrain_on_full:
        X_full = pd.concat([X_train, X_val], ignore_index=True)
        y_full = pd.concat([y_train, y_val], ignore_index=True)
        print(f"\nWill retrain final models on combined data: {len(X_full)} samples")
    else:
        X_full, y_full = None, None

    print("\n" + "=" * 60)
    print("TRAINING MODELS WITH K-FOLD CV AND OPTUNA")
    print("=" * 60)

    # Linear Regression
    lr_model, lr_rmse, lr_prep = train_linear_regression(X_train, y_train, X_val, y_val, X_full, y_full)
    results["linear_regression"] = {"model": lr_model, "rmse": lr_rmse, "preprocessor": lr_prep}

    # Lasso with Optuna
    lasso_model, lasso_rmse, lasso_prep = train_lasso_with_optuna(X_train, y_train, X_val, y_val, n_trials, X_full, y_full)
    results["lasso"] = {"model": lasso_model, "rmse": lasso_rmse, "preprocessor": lasso_prep}

    # Polynomial Regression with Optuna
    poly_model, poly_rmse, poly_prep = train_polynomial_regression_with_optuna(X_train, y_train, X_val, y_val, n_trials, X_full, y_full)
    results["polynomial"] = {"model": poly_model, "rmse": poly_rmse, "preprocessor": poly_prep}

    # CatBoost with Optuna (GPU enabled)
    cat_model, cat_rmse, cat_features = train_catboost_with_optuna(X_train, y_train, X_val, y_val, n_trials, X_full, y_full, use_gpu=True)
    results["catboost"] = {"model": cat_model, "rmse": cat_rmse, "cat_features": cat_features}

    # Summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (Validation RMSE)")
    print("=" * 60)
    sorted_results = sorted(results.items(), key=lambda x: x[1]["rmse"])
    for name, data in sorted_results:
        retrained_note = " [retrained on full data]" if retrain_on_full else ""
        print(f"  {name:20s}: RMSE = {data['rmse']:.4f}{retrained_note}")
    print("=" * 60)

    best_name = sorted_results[0][0]
    print(f"\nBest model: {best_name} (RMSE: {sorted_results[0][1]['rmse']:.4f})")
    if retrain_on_full:
        print("Note: Final models are retrained on full data (train + val) for better predictions")

    return results, best_name
