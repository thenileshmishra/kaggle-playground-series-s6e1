"""Model training with MLflow, K-Fold CV, and Optuna tuning.

Improvements for large tabular data (630k train, 270k test):
- OOF stacking to prevent leakage
- Huber loss for robustness to outliers
- Extended CatBoost search space
- TPESampler with multivariate=True for better hyperparameter correlation
- MedianPruner for early stopping of bad trials
- ElasticNetCV meta-learner for better regularization
"""

import mlflow
import mlflow.sklearn
import mlflow.catboost
import mlflow.lightgbm
import yaml
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import numpy as np
from sklearn.linear_model import Lasso, ElasticNetCV
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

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
# Huber delta: balances MSE (small errors) and MAE (large errors) for outlier robustness
HUBER_DELTA = 1.0


def predict_catboost_ensemble(models, X):
    """Average predictions from multiple CatBoost models."""
    preds = [m.predict(X) for m in models]
    return np.mean(preds, axis=0)


def predict_lightgbm_ensemble(models, X):
    """Average predictions from multiple LightGBM models."""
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


def create_optuna_study(direction="minimize"):
    """Create Optuna study with improved sampler and pruner.

    - TPESampler(multivariate=True): Models parameter correlations for better search
    - MedianPruner: Stops unpromising trials early based on intermediate values
    """
    sampler = TPESampler(
        multivariate=True,  # Models correlations between hyperparameters
        seed=RANDOM_STATE,
    )
    pruner = MedianPruner(
        n_startup_trials=5,  # Don't prune first 5 trials
        n_warmup_steps=2,    # Wait for 2 CV folds before pruning
    )
    return optuna.create_study(
        direction=direction,
        sampler=sampler,
        pruner=pruner,
    )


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
    study = create_optuna_study(direction="minimize")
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
            full_pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("regressor", Lasso(alpha=best_alpha, random_state=RANDOM_STATE, max_iter=10000))
            ])
            full_pipeline.fit(X_train, y_train)
            mlflow.sklearn.log_model(model, "model")
            print(f"Lasso | CV RMSE: {study.best_value:.4f} | Val RMSE: {val_rmse:.4f}")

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
    """CatBoost with extended Optuna search space, Huber loss, and OOF predictions.

    Improvements:
    - Huber loss: Robust to outliers, reduces impact of extreme values
    - Extended search space: CTR params, leaf estimation for better categorical handling
    - OOF predictions: Returns out-of-fold predictions for leak-free stacking
    """
    setup_mlflow()
    task_type = "GPU" if use_gpu else "CPU"
    print(f"CatBoost task_type: {task_type}")
    _, categorical_cols = detect_column_types(X_train)
    cat_features = [X_train.columns.get_loc(col) for col in categorical_cols]

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        learning_rate = trial.suggest_float("learning_rate", 0.005, 0.15, log=True)

        # Coupled iterations: lower LR needs more iterations
        if learning_rate < 0.02:
            iterations = trial.suggest_int("iterations", 2000, 5000)
        else:
            iterations = trial.suggest_int("iterations", 500, 2000)

        params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": trial.suggest_int("depth", 6, 10),

            # REGULARIZATION
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 100.0, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),

            # SUBSAMPLING
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),

            # TREE STRUCTURE
            "grow_policy": trial.suggest_categorical(
                "grow_policy", ["SymmetricTree", "Lossguide"] if use_gpu else ["SymmetricTree", "Depthwise"]
            ),

            # Bootstrap type (Bayesian required for bagging_temperature on GPU)
            "bootstrap_type": "Bayesian",

            # NOISE REGULARIZATION
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),

            # === NEW: Extended search space for better accuracy ===
            # CTR (Counter-based features) parameters for categorical handling
            "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 4),
            # Higher values capture more complex categorical interactions

            "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 25),
            # Controls when to use one-hot vs CTR encoding

            # Leaf estimation: improves prediction accuracy at leaves
            "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 10),
            "leaf_estimation_method": trial.suggest_categorical(
                "leaf_estimation_method", ["Newton", "Gradient"]
            ),
            # Newton is more accurate but slower; Gradient is faster

            # Huber loss: robust to outliers, critical for large noisy datasets
            "loss_function": f"Huber:delta={HUBER_DELTA}",
            # RMSE for evaluation to match competition metric
            "eval_metric": "RMSE",

            "task_type": task_type,
            "verbose": False,
        }

        # rsm not supported on GPU
        if not use_gpu:
            params["rsm"] = trial.suggest_float("rsm", 0.5, 1.0)
            # border_count controls discretization resolution (CPU only)
            params["border_count"] = trial.suggest_int("border_count", 32, 255)

        rmse_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train)):
            X_tr, X_vl = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = CatBoostRegressor(
                **params,
                random_seed=RANDOM_STATE,
                devices="0",
            )

            model.fit(
                X_tr, y_tr,
                cat_features=cat_features,
                eval_set=(X_vl, y_vl),
                early_stopping_rounds=100,
                verbose=False,
            )

            preds = model.predict(X_vl)
            fold_rmse = np.sqrt(mean_squared_error(y_vl, preds))
            rmse_scores.append(fold_rmse)

            # Report intermediate value for pruning
            trial.report(np.mean(rmse_scores), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return np.mean(rmse_scores)

    print(f"\nTuning CatBoost with {n_trials} Optuna trials...")
    study = create_optuna_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print("Best params:", best_params)
    print(f"Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="catboost_huber_v3"):
        log_dataset_info()
        mlflow.log_param("model_type", "CatBoost")
        mlflow.log_param("loss_function", f"Huber:delta={HUBER_DELTA}")
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)
        mlflow.log_param("n_seeds", len(seeds))

        for k, v in best_params.items():
            mlflow.log_param(k, v)

        # === Generate OOF predictions to prevent stacking leakage ===
        # Each sample is predicted by a model that never saw it during training
        oof_preds = np.zeros(len(X_train))
        fold_models = []  # Store models from each fold for later use

        print("Generating OOF predictions...")
        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train)):
            X_tr, X_vl = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = CatBoostRegressor(
                **best_params,
                loss_function=f"Huber:delta={HUBER_DELTA}",
                eval_metric="RMSE",
                task_type=task_type,
                devices="0",
                random_seed=RANDOM_STATE,
                verbose=False,
            )

            model.fit(
                X_tr, y_tr,
                cat_features=cat_features,
                eval_set=(X_vl, y_vl),
                early_stopping_rounds=100,
                verbose=False,
            )

            # OOF predictions for this fold
            oof_preds[val_idx] = model.predict(X_vl)
            fold_models.append(model)

        oof_rmse = np.sqrt(mean_squared_error(y_train, oof_preds))
        mlflow.log_metric("oof_rmse", oof_rmse)
        print(f"CatBoost OOF RMSE: {oof_rmse:.4f}")

        # Multi-seed ensemble for final models (validation/test predictions)
        models = []
        val_preds = []

        for seed in seeds:
            model = CatBoostRegressor(
                **best_params,
                loss_function=f"Huber:delta={HUBER_DELTA}",
                eval_metric="RMSE",
                task_type=task_type,
                devices="0",
                random_seed=seed,
                verbose=False,
            )

            model.fit(
                X_train, y_train,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                early_stopping_rounds=100,
                verbose=False,
            )

            models.append(model)
            val_preds.append(model.predict(X_val))

        val_preds_mean = np.mean(val_preds, axis=0)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds_mean))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)

        # Retrain on full data
        if X_full is not None and y_full is not None:
            _, cat_cols_full = detect_column_types(X_full)
            cat_features_full = [X_full.columns.get_loc(col) for col in cat_cols_full]

            final_models = []
            for seed in seeds:
                final_model = CatBoostRegressor(
                    **best_params,
                    loss_function=f"Huber:delta={HUBER_DELTA}",
                    eval_metric="RMSE",
                    task_type=task_type,
                    devices="0",
                    random_seed=seed,
                    verbose=False,
                )
                final_model.fit(X_full, y_full, cat_features=cat_features_full, verbose=False)
                final_models.append(final_model)

            mlflow.log_param("retrained_on_full_data", True)
            mlflow.catboost.log_model(final_models[0], "model")

            print(
                f"\nCatBoost ENSEMBLE | OOF RMSE: {oof_rmse:.4f} | "
                f"Val RMSE: {val_rmse:.4f} | Retrained on full data"
            )

            # Return OOF predictions for stacking
            return final_models, val_rmse, cat_features_full, oof_preds, best_params

        print(f"\nCatBoost ENSEMBLE | OOF RMSE: {oof_rmse:.4f} | Val RMSE: {val_rmse:.4f}")
        return models, val_rmse, cat_features, oof_preds, best_params


def train_lightgbm_with_optuna(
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
    """LightGBM with Huber loss, Optuna tuning, and OOF predictions.

    Improvements:
    - Huber loss: Robust to outliers
    - OOF predictions: For leak-free stacking
    - Early pruning: Stops bad trials quickly
    """
    setup_mlflow()
    device = "gpu" if use_gpu else "cpu"
    print(f"LightGBM device: {device}")

    preprocessor = create_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        learning_rate = trial.suggest_float("learning_rate", 0.005, 0.15, log=True)

        if learning_rate < 0.02:
            n_estimators = trial.suggest_int("n_estimators", 2000, 5000)
        else:
            n_estimators = trial.suggest_int("n_estimators", 500, 2000)

        params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": trial.suggest_int("max_depth", 6, 12),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),

            # REGULARIZATION
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),

            # SUBSAMPLING
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),

            # Huber loss: robust to outliers in large datasets
            "objective": "huber",
            "huber_delta": HUBER_DELTA,
            # RMSE for evaluation
            "metric": "rmse",

            "device": device,
            "verbose": -1,
            "random_state": RANDOM_STATE,
        }

        rmse_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train_t)):
            X_tr, X_vl = X_train_t[train_idx], X_train_t[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = LGBMRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)])

            preds = model.predict(X_vl)
            fold_rmse = np.sqrt(mean_squared_error(y_vl, preds))
            rmse_scores.append(fold_rmse)

            # Report for pruning
            trial.report(np.mean(rmse_scores), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return np.mean(rmse_scores)

    print(f"\nTuning LightGBM with {n_trials} Optuna trials...")
    study = create_optuna_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print("Best params:", best_params)
    print(f"Best CV RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="lightgbm_huber"):
        log_dataset_info()
        mlflow.log_param("model_type", "LightGBM")
        mlflow.log_param("objective", "huber")
        mlflow.log_param("device", device)
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("n_optuna_trials", n_trials)
        mlflow.log_param("n_seeds", len(seeds))

        for k, v in best_params.items():
            mlflow.log_param(k, v)

        # === Generate OOF predictions ===
        oof_preds = np.zeros(len(X_train_t))

        print("Generating OOF predictions...")
        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train_t)):
            X_tr, X_vl = X_train_t[train_idx], X_train_t[val_idx]
            y_tr, y_vl = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = LGBMRegressor(
                **best_params,
                objective="huber",
                huber_delta=HUBER_DELTA,
                metric="rmse",
                device=device,
                verbose=-1,
                random_state=RANDOM_STATE,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)])
            oof_preds[val_idx] = model.predict(X_vl)

        oof_rmse = np.sqrt(mean_squared_error(y_train, oof_preds))
        mlflow.log_metric("oof_rmse", oof_rmse)
        print(f"LightGBM OOF RMSE: {oof_rmse:.4f}")

        # Multi-seed ensemble
        models = []
        val_preds = []

        for seed in seeds:
            model = LGBMRegressor(
                **best_params,
                objective="huber",
                huber_delta=HUBER_DELTA,
                metric="rmse",
                device=device,
                verbose=-1,
                random_state=seed,
            )
            model.fit(X_train_t, y_train, eval_set=[(X_val_t, y_val)])
            models.append(model)
            val_preds.append(model.predict(X_val_t))

        val_preds_mean = np.mean(val_preds, axis=0)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_preds_mean))

        mlflow.log_metric("cv_rmse", study.best_value)
        mlflow.log_metric("val_rmse", val_rmse)

        if X_full is not None and y_full is not None:
            full_preprocessor = create_preprocessor(X_full)
            X_full_t = full_preprocessor.fit_transform(X_full)

            final_models = []
            for seed in seeds:
                final_model = LGBMRegressor(
                    **best_params,
                    objective="huber",
                    huber_delta=HUBER_DELTA,
                    metric="rmse",
                    device=device,
                    verbose=-1,
                    random_state=seed,
                )
                final_model.fit(X_full_t, y_full)
                final_models.append(final_model)

            mlflow.log_param("retrained_on_full_data", True)
            mlflow.lightgbm.log_model(final_models[0], "model")

            print(
                f"\nLightGBM ENSEMBLE | OOF RMSE: {oof_rmse:.4f} | "
                f"Val RMSE: {val_rmse:.4f} | Retrained on full data"
            )

            return final_models, val_rmse, full_preprocessor, oof_preds, best_params

        print(f"\nLightGBM ENSEMBLE | OOF RMSE: {oof_rmse:.4f} | Val RMSE: {val_rmse:.4f}")
        return models, val_rmse, preprocessor, oof_preds, best_params


def train_stacking_model(
    X_train,
    y_train,
    X_val,
    y_val,
    catboost_models,
    lightgbm_models,
    cat_features,
    lgb_preprocessor,
    cat_oof_preds,
    lgb_oof_preds,
    X_full=None,
    y_full=None,
):
    """Stacking model using OOF predictions to prevent data leakage.

    Key improvement: Uses out-of-fold predictions instead of in-sample predictions.
    This prevents the meta-learner from seeing the same data twice, which would
    cause overfitting and poor generalization on test data.

    Uses ElasticNetCV: Combines L1 (feature selection) and L2 (stability)
    regularization for better generalization than pure Lasso.
    """
    setup_mlflow()
    print("\nTraining Stacking Model (CatBoost + LightGBM) with OOF predictions...")

    # === FIX: Use OOF predictions for training meta-model ===
    # This prevents leakage: each prediction was made by a model
    # that never saw that sample during training
    meta_train_features = np.column_stack([cat_oof_preds, lgb_oof_preds])

    # For validation, use ensemble predictions (these are truly unseen)
    lgb_X_val_t = lgb_preprocessor.transform(X_val)
    cat_val_preds = predict_catboost_ensemble(catboost_models, X_val)
    lgb_val_preds = predict_lightgbm_ensemble(lightgbm_models, lgb_X_val_t)
    meta_val_features = np.column_stack([cat_val_preds, lgb_val_preds])

    with mlflow.start_run(run_name="stacking_oof_elasticnet"):
        log_dataset_info()
        mlflow.log_param("model_type", "Stacking_OOF")
        mlflow.log_param("base_models", "CatBoost+LightGBM")
        mlflow.log_param("meta_learner", "ElasticNetCV")
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("uses_oof_predictions", True)

        # ElasticNetCV: Better than LassoCV for stacking
        # - L1 ratio controls mix of L1/L2: 0.5 = equal blend
        # - Provides feature selection (L1) + stability (L2)
        meta_model = ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],  # Search different L1/L2 mixes
            alphas=np.logspace(-4, 1, 50),
            cv=N_FOLDS,
            random_state=RANDOM_STATE,
            max_iter=10000,
        )
        meta_model.fit(meta_train_features, y_train)

        mlflow.log_param("meta_alpha", meta_model.alpha_)
        mlflow.log_param("meta_l1_ratio", meta_model.l1_ratio_)

        # Validation prediction
        y_pred_val = meta_model.predict(meta_val_features)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

        mlflow.log_metric("val_rmse", val_rmse)

        print(f"Stacking | Alpha: {meta_model.alpha_:.6f} | "
              f"L1 ratio: {meta_model.l1_ratio_:.2f} | Val RMSE: {val_rmse:.4f}")

        if X_full is not None and y_full is not None:
            print("Retraining stacking on full data...")
            full_lgb_preprocessor = create_preprocessor(X_full)
            lgb_X_full_t = full_lgb_preprocessor.fit_transform(X_full)

            # For full data, use ensemble predictions (no OOF available)
            meta_full_features = np.column_stack([
                predict_catboost_ensemble(catboost_models, X_full),
                predict_lightgbm_ensemble(lightgbm_models, lgb_X_full_t),
            ])

            final_meta_model = ElasticNetCV(
                l1_ratio=[meta_model.l1_ratio_],  # Use best L1 ratio
                alphas=[meta_model.alpha_],
                cv=N_FOLDS,
                random_state=RANDOM_STATE,
                max_iter=10000,
            )
            final_meta_model.fit(meta_full_features, y_full)

            mlflow.log_param("retrained_on_full_data", True)
            mlflow.sklearn.log_model(final_meta_model, "model")

            print(f"Stacking | Val RMSE: {val_rmse:.4f} | Retrained on full data")

            return final_meta_model, val_rmse, full_lgb_preprocessor

    return meta_model, val_rmse, lgb_preprocessor


def train_all_models(X_train, y_train, X_val, y_val, n_trials=30, retrain_on_full=True, use_gpu=True):
    """Train all models and return results.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        n_trials: Number of Optuna trials
        retrain_on_full: If True, retrain best hyperparameters on train+val combined
        use_gpu: If True, use GPU for CatBoost and LightGBM
    """
    import pandas as pd

    results = {}

    if retrain_on_full:
        X_full = pd.concat([X_train, X_val], ignore_index=True)
        y_full = pd.concat([y_train, y_val], ignore_index=True)
        print(f"\nWill retrain final models on combined data: {len(X_full)} samples")
    else:
        X_full, y_full = None, None

    print("\n" + "=" * 60)
    print("TRAINING MODELS WITH K-FOLD CV, OPTUNA, AND OOF STACKING")
    print("=" * 60)

    # Lasso with Optuna
    lasso_model, lasso_rmse, lasso_prep = train_lasso_with_optuna(
        X_train, y_train, X_val, y_val, n_trials, X_full, y_full
    )
    results["lasso"] = {"model": lasso_model, "rmse": lasso_rmse, "preprocessor": lasso_prep}

    # CatBoost with Optuna - now returns OOF predictions
    cat_result = train_catboost_with_optuna(
        X_train, y_train, X_val, y_val, n_trials, X_full, y_full, use_gpu=use_gpu
    )
    cat_models, cat_rmse, cat_features, cat_oof_preds, cat_best_params = cat_result
    results["catboost"] = {
        "model": cat_models, "rmse": cat_rmse, "cat_features": cat_features,
        "oof_preds": cat_oof_preds, "best_params": cat_best_params
    }

    # LightGBM with Optuna - now returns OOF predictions
    lgb_result = train_lightgbm_with_optuna(
        X_train, y_train, X_val, y_val, n_trials, X_full, y_full, use_gpu=use_gpu
    )
    lgb_models, lgb_rmse, lgb_prep, lgb_oof_preds, lgb_best_params = lgb_result
    results["lightgbm"] = {
        "model": lgb_models, "rmse": lgb_rmse, "preprocessor": lgb_prep,
        "oof_preds": lgb_oof_preds, "best_params": lgb_best_params
    }

    # Stacking with OOF predictions (leak-free)
    stack_model, stack_rmse, stack_prep = train_stacking_model(
        X_train, y_train, X_val, y_val,
        cat_models, lgb_models, cat_features, lgb_prep,
        cat_oof_preds, lgb_oof_preds,  # Pass OOF predictions
        X_full, y_full,
    )
    results["stacking"] = {"model": stack_model, "rmse": stack_rmse, "preprocessor": stack_prep}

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
