"""Main script to run the training pipeline."""

from training.data_loader import prepare_data
from training.model import train_all_models, predict_catboost_ensemble
from training.predict import save_submission


def main():
    """Run the training pipeline with K-Fold CV and Optuna tuning."""
    print("Loading and preparing data...")
    X_train, X_val, y_train, y_val, X_test, test_ids = prepare_data()

    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")

    # Train all models
    results, best_model_name = train_all_models(
        X_train, y_train, X_val, y_val, n_trials=30
    )

    # Generate predictions with best model
    print(f"\nGenerating predictions with {best_model_name}...")
    best_result = results[best_model_name]

    if best_model_name == "catboost":
        # CatBoost returns list of models - average their predictions
        predictions = predict_catboost_ensemble(best_result["model"], X_test)
    else:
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
