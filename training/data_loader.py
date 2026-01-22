"""Data loading and preprocessing module."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from training.config import (
    TRAIN_FEATURES_PATH,
    TEST_FEATURES_PATH,
    ORIGINAL_TEST_PATH,
    TARGET_COL,
    ID_COL,
    RANDOM_STATE,
    TEST_SIZE,
)


def load_data():
    """Load feature engineered train and test datasets."""
    train_df = pd.read_csv(TRAIN_FEATURES_PATH)
    test_df = pd.read_csv(TEST_FEATURES_PATH)
    return train_df, test_df


def load_test_ids():
    """Load test IDs from original test file for submission."""
    original_test = pd.read_csv(ORIGINAL_TEST_PATH, usecols=[ID_COL])
    return original_test[ID_COL]


def detect_column_types(df):
    """Dynamically detect numerical and categorical columns."""
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numerical_cols, categorical_cols


def get_features_and_target(df, is_train=True):
    """Extract features and target from dataframe."""
    if is_train:
        # For training data, separate features and target
        if TARGET_COL not in df.columns:
            raise ValueError(f"Target column '{TARGET_COL}' not found in training data")
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        return X, y
    else:
        # For test data, all columns are features
        return df


def create_preprocessor(X):
    """Create preprocessing pipeline with dynamic column detection."""
    numerical_cols, categorical_cols = detect_column_types(X)

    transformers = []
    if numerical_cols:
        transformers.append(("num", StandardScaler(), numerical_cols))
    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor


def prepare_data():
    """Load and prepare data for training."""
    train_df, test_df = load_data()

    X, y = get_features_and_target(train_df, is_train=True)
    X_test = get_features_and_target(test_df, is_train=False)
    test_ids = load_test_ids()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    return X_train, X_val, y_train, y_val, X_test, test_ids
