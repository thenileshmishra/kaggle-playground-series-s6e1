"""Main script to run the training pipeline."""

from training.data_loader import prepare_data, create_preprocessor
from training.model import (
    train_all_models,
    predict_catboost_ensemble,
    predict_lightgbm_ensemble,
)
from training.predict import save_submission


def main():
    """Run the training pipeline with K-Fold CV and Optuna tuning."""
    print("Loading and preparing data...")
    X_train, X_val, y_train, y_val, X_test, test_ids = prepare_data()

    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")

    # Train all models (use_gpu=False since GPU is not available)
    results, best_model_name = train_all_models(
        X_train, y_train, X_val, y_val, n_trials=30, use_gpu=False
    )

    # Generate predictions with best model
    print(f"\nGenerating predictions with {best_model_name}...")
    best_result = results[best_model_name]

    if best_model_name == "catboost":
        # CatBoost returns list of models - average their predictions
        predictions = predict_catboost_ensemble(best_result["model"], X_test)
    elif best_model_name == "lightgbm":
        # LightGBM needs preprocessing
        lgb_preprocessor = best_result["preprocessor"]
        X_test_t = lgb_preprocessor.transform(X_test)
        predictions = predict_lightgbm_ensemble(best_result["model"], X_test_t)
    elif best_model_name == "stacking":
        # Stacking needs both CatBoost and LightGBM predictions
        cat_models = results["catboost"]["model"]
        lgb_models = results["lightgbm"]["model"]
        lgb_preprocessor = best_result["preprocessor"]
        X_test_lgb = lgb_preprocessor.transform(X_test)

        import numpy as np
        cat_preds = predict_catboost_ensemble(cat_models, X_test)
        lgb_preds = predict_lightgbm_ensemble(lgb_models, X_test_lgb)
        meta_features = np.column_stack([cat_preds, lgb_preds])
        predictions = best_result["model"].predict(meta_features)
    else:
        # Lasso or other sklearn models
        predictions = best_result["model"].predict(X_test)

    # Save submission
    print("\nSaving submission file...")
    submission_df = save_submission(test_ids, predictions)

    print("\nSubmission preview:")
    print(submission_df.head())
    print(f"\nBest Model: {best_model_name} | RMSE: {best_result['rmse']:.4f}")

    return results, best_model_name, submission_df


if __name__ == "__main__":
    main()
