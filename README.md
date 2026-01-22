# Exam Score Prediction

A machine learning project for the [Kaggle Playground Series S6E1](https://www.kaggle.com/competitions/playground-series-s6e1) competition, predicting student exam scores based on various academic and lifestyle factors.

## Problem Statement

The objective is to predict students' exam scores using features such as study hours, class attendance, sleep patterns, and other demographic factors. This is a regression task evaluated using Root Mean Squared Error (RMSE).

## Tech Stack

- **Python 3.13** - Core programming language
- **Scikit-learn** - Machine learning algorithms and preprocessing
- **CatBoost** - Gradient boosting for structured data
- **MLflow** - Experiment tracking and model versioning
- **DVC** - Data version control for dataset management
- **Pandas & NumPy** - Data manipulation and analysis

## Models Implemented

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline linear model |
| Lasso | L1 regularized linear regression |
| Ridge | L2 regularized linear regression |
| Random Forest | Ensemble of decision trees |
| Neural Network | Multi-layer perceptron (MLP) with 3 hidden layers |
| CatBoost | Gradient boosting with native categorical support |

## Key Features

- **Dynamic Feature Detection**: Automatically detects numerical and categorical columns, adapting to feature engineering changes
- **MLflow Integration**: Full experiment tracking with parameters, metrics, and model artifacts
- **DVC Pipeline**: Version-controlled datasets enabling reproducible experiments
- **Modular Architecture**: Clean separation between data loading, preprocessing, training, and prediction

## Results

Best performing model: **CatBoost**
- Validation RMSE: 9.37
- Validation R²: 0.75

## Getting Started

### Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Running Training

```bash
python -m training.main
```

### MLflow UI

View experiment results at `http://127.0.0.1:5000`:

```bash
mlflow ui --backend-store-uri mlruns --port 5000
```

### Data Version Control

Pull versioned datasets:

```bash
dvc pull
```

## Usage

```python
from training.data_loader import prepare_data
from training.model import train_all_models, train_catboost

# Load data
X_train, X_val, y_train, y_val, X_test, test_ids = prepare_data()

# Train all models and compare
results = train_all_models(X_train, y_train, X_val, y_val)

# Or train a specific model
model, metrics = train_catboost(X_train, y_train, X_val, y_val)
```

## License

MIT License
