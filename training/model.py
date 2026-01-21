"""Model training module with MLflow tracking."""

import mlflow
import mlflow.sklearn
import mlflow.catboost
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
import numpy as np

from training.config import MLFLOW_TRACKING_URI, EXPERIMENT_NAME, RANDOM_STATE
from training.data_loader import create_preprocessor, detect_column_types


def setup_mlflow():
    """Configure MLflow tracking."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def get_models():
    """Return dictionary of available models with their parameters."""
    return {
        "linear_regression": {
            "model": LinearRegression(),
            "params": {},
        },
        "lasso": {
            "model": Lasso(alpha=1.0, random_state=RANDOM_STATE),
            "params": {"alpha": 1.0, "random_state": RANDOM_STATE},
        },
        "ridge": {
            "model": Ridge(alpha=1.0, random_state=RANDOM_STATE),
            "params": {"alpha": 1.0, "random_state": RANDOM_STATE},
        },
        "random_forest": {
            "model": RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "params": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": RANDOM_STATE,
            },
        },
    }


def create_model_pipeline(model, X_train):
    """Create model pipeline with dynamic preprocessing."""
    preprocessor = create_preprocessor(X_train)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ]
    )
    return pipeline


def evaluate_model(y_true, y_pred):
    """Calculate evaluation metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def train_sklearn_model(X_train, y_train, X_val, y_val, model_name="linear_regression"):
    """Train sklearn model and log with MLflow."""
    setup_mlflow()

    models = get_models()
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")

    model_config = models[model_name]

    with mlflow.start_run(run_name=f"{model_name}_model"):
        # Log parameters
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))

        for param_name, param_value in model_config["params"].items():
            mlflow.log_param(param_name, param_value)

        # Create and train model
        pipeline = create_model_pipeline(model_config["model"], X_train)
        pipeline.fit(X_train, y_train)

        # Predict
        y_pred_train = pipeline.predict(X_train)
        y_pred_val = pipeline.predict(X_val)

        # Calculate metrics
        train_metrics = evaluate_model(y_train, y_pred_train)
        val_metrics = evaluate_model(y_val, y_pred_val)

        # Log metrics
        for name, value in train_metrics.items():
            mlflow.log_metric(f"train_{name}", value)
        for name, value in val_metrics.items():
            mlflow.log_metric(f"val_{name}", value)

        # Log model
        mlflow.sklearn.log_model(pipeline, "model")

        # Print metrics
        print("\n" + "=" * 50)
        print(f"{model_name.upper()} Training Metrics:")
        print(f"  RMSE: {train_metrics['rmse']:.4f}")
        print(f"  MAE:  {train_metrics['mae']:.4f}")
        print(f"  R2:   {train_metrics['r2']:.4f}")
        print(f"\n{model_name.upper()} Validation Metrics:")
        print(f"  RMSE: {val_metrics['rmse']:.4f}")
        print(f"  MAE:  {val_metrics['mae']:.4f}")
        print(f"  R2:   {val_metrics['r2']:.4f}")
        print("=" * 50 + "\n")

        run_id = mlflow.active_run().info.run_id
        print(f"MLflow Run ID: {run_id}")

    return pipeline, val_metrics


def train_catboost(X_train, y_train, X_val, y_val, params=None):
    """Train CatBoost model and log with MLflow."""
    setup_mlflow()

    # Dynamically detect categorical features
    _, categorical_cols = detect_column_types(X_train)
    cat_features = [X_train.columns.get_loc(col) for col in categorical_cols]

    # Default CatBoost parameters
    default_params = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3,
        "random_seed": RANDOM_STATE,
        "verbose": 100,
        "early_stopping_rounds": 50,
    }

    if params:
        default_params.update(params)

    with mlflow.start_run(run_name="catboost_model"):
        # Log parameters
        mlflow.log_param("model_type", "CatBoost")
        for param_name, param_value in default_params.items():
            mlflow.log_param(param_name, param_value)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))
        mlflow.log_param("num_cat_features", len(cat_features))

        # Create and train model
        model = CatBoostRegressor(**default_params)
        model.fit(
            X_train,
            y_train,
            cat_features=cat_features,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )

        # Predict
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)

        # Calculate metrics
        train_metrics = evaluate_model(y_train, y_pred_train)
        val_metrics = evaluate_model(y_val, y_pred_val)

        # Log metrics
        for name, value in train_metrics.items():
            mlflow.log_metric(f"train_{name}", value)
        for name, value in val_metrics.items():
            mlflow.log_metric(f"val_{name}", value)

        # Log model
        mlflow.catboost.log_model(model, "model")

        # Print metrics
        print("\n" + "=" * 50)
        print("CATBOOST Training Metrics:")
        print(f"  RMSE: {train_metrics['rmse']:.4f}")
        print(f"  MAE:  {train_metrics['mae']:.4f}")
        print(f"  R2:   {train_metrics['r2']:.4f}")
        print("\nCATBOOST Validation Metrics:")
        print(f"  RMSE: {val_metrics['rmse']:.4f}")
        print(f"  MAE:  {val_metrics['mae']:.4f}")
        print(f"  R2:   {val_metrics['r2']:.4f}")
        print("=" * 50 + "\n")

        run_id = mlflow.active_run().info.run_id
        print(f"MLflow Run ID: {run_id}")

    return model, val_metrics


def train_all_models(X_train, y_train, X_val, y_val):
    """Train all available models and return results."""
    results = {}

    # Train sklearn models
    for model_name in get_models().keys():
        print(f"\n{'='*60}")
        print(f"Training {model_name}...")
        print("=" * 60)
        model, metrics = train_sklearn_model(X_train, y_train, X_val, y_val, model_name)
        results[model_name] = {"model": model, "metrics": metrics}

    # Train CatBoost
    print(f"\n{'='*60}")
    print("Training CatBoost...")
    print("=" * 60)
    model, metrics = train_catboost(X_train, y_train, X_val, y_val)
    results["catboost"] = {"model": model, "metrics": metrics}

    # Print comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (Validation RMSE)")
    print("=" * 60)
    sorted_results = sorted(results.items(), key=lambda x: x[1]["metrics"]["rmse"])
    for model_name, data in sorted_results:
        print(f"  {model_name:20s}: RMSE={data['metrics']['rmse']:.4f}, R2={data['metrics']['r2']:.4f}")
    print("=" * 60)

    return results
