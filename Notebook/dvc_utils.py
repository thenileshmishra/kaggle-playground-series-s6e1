"""
DVC Utility for Feature Engineering Versioning

Usage in eda.ipynb:
    from dvc_utils import save_features

    # Save and version your feature-engineered dataset
    save_features(df, "train_features", version="v1", message="Added polynomial features")
"""
import os
import subprocess
from datetime import datetime
from pathlib import Path

FEATURES_DIR = Path(__file__).parent.parent / "features"


def save_features(df, name: str, version: str = None, message: str = None):
    """
    Save a DataFrame to the features folder and track it with DVC.

    Args:
        df: pandas DataFrame to save
        name: Base name for the file (e.g., "train_features")
        version: Optional version tag (e.g., "v1"). If None, uses timestamp
        message: Optional git commit message describing the changes

    Returns:
        Path to the saved file
    """
    FEATURES_DIR.mkdir(exist_ok=True)

    # Generate filename
    if version is None:
        version = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"{name}_{version}.csv"
    filepath = FEATURES_DIR / filename

    # Save the DataFrame
    df.to_csv(filepath, index=False)
    print(f"Saved: {filepath}")

    # Track with DVC
    try:
        subprocess.run(["dvc", "add", str(filepath)], check=True, capture_output=True)
        print(f"DVC tracked: {filename}")

        # Stage the .dvc file for git
        dvc_file = str(filepath) + ".dvc"
        gitignore_file = FEATURES_DIR / ".gitignore"

        subprocess.run(["git", "add", dvc_file, str(gitignore_file)], check=True, capture_output=True)

        # Commit if message provided
        if message:
            commit_msg = f"feat: {message} ({filename})"
            subprocess.run(["git", "commit", "-m", commit_msg], check=True, capture_output=True)
            print(f"Committed: {commit_msg}")
        else:
            print("Staged .dvc file. Run 'git commit' to save the version.")

    except subprocess.CalledProcessError as e:
        print(f"DVC/Git error: {e.stderr.decode() if e.stderr else str(e)}")

    return filepath


def list_feature_versions():
    """List all tracked feature versions."""
    if not FEATURES_DIR.exists():
        print("No features directory found.")
        return []

    dvc_files = list(FEATURES_DIR.glob("*.dvc"))
    versions = [f.stem for f in dvc_files]

    print("Tracked feature versions:")
    for v in versions:
        print(f"  - {v}")

    return versions
