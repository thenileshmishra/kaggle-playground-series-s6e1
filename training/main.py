"""Main script to run the training pipeline."""

from training.data_loader import prepare_data
from training.model import train_all_models
from training.predict import generate_predictions, save_submission


def main():
    """Run the complete training pipeline."""
    print("Loading and preparing data...")
    X_train, X_val, y_train, y_val, X_test, test_ids = prepare_data()

    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")

    print("\nTraining all models...")
    results = train_all_models(X_train, y_train, X_val, y_val)

    # Get best model based on validation RMSE
    best_model_name = min(results, key=lambda x: results[x]["metrics"]["rmse"])
    best_model = results[best_model_name]["model"]
    best_metrics = results[best_model_name]["metrics"]

    print(f"\nBest model: {best_model_name} (RMSE: {best_metrics['rmse']:.4f})")

    print("\nGenerating predictions with best model...")
    predictions = generate_predictions(best_model, X_test, test_ids)

    print("\nSaving submission file...")
    submission_df = save_submission(test_ids, predictions)

    print("\nSubmission preview:")
    print(submission_df.head())

    return results, best_model, submission_df


if __name__ == "__main__":
    main()
