"""Configuration settings for the training pipeline."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
FEATURES_DIR = BASE_DIR / "features"
OUTPUT_DIR = BASE_DIR / "output"

# Feature engineered data paths
TRAIN_FEATURES_PATH = FEATURES_DIR / "train_features_v3.csv"
TEST_FEATURES_PATH = FEATURES_DIR / "test_features_v3.csv"

# Original data paths (for ID column extraction)
ORIGINAL_TEST_PATH = DATA_DIR / "test.csv"

SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"

# MLflow settings
MLFLOW_TRACKING_URI = str(BASE_DIR / "mlruns")
EXPERIMENT_NAME = "exam_score_prediction"

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target and ID columns
TARGET_COL = "exam_score"
ID_COL = "id"
