"""Prediction module for generating test predictions."""

import pandas as pd

from training.config import SUBMISSION_PATH, OUTPUT_DIR, ID_COL, TARGET_COL


def generate_predictions(model, X_test, test_ids):
    """Generate predictions on test data."""
    predictions = model.predict(X_test)
    return predictions


def save_submission(test_ids, predictions):
    """Save predictions to submission file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    submission_df = pd.DataFrame({
        ID_COL: test_ids,
        TARGET_COL: predictions,
    })

    submission_df.to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission saved to: {SUBMISSION_PATH}")

    return submission_df
