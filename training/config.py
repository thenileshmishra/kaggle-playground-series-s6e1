"""Configuration settings for the training pipeline."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "output"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"

# MLflow settings
MLFLOW_TRACKING_URI = str(BASE_DIR / "mlruns")
EXPERIMENT_NAME = "exam_score_prediction"

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature columns
TARGET_COL = "exam_score"
ID_COL = "id"

NUMERICAL_COLS = ["age", "study_hours", "class_attendance", "sleep_hours"]
CATEGORICAL_COLS = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]
