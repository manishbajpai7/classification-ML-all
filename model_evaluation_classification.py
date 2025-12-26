import os
import json
import logging
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class ModelEvaluationError(Exception):
    pass


# ----------------------------
# Load Data
# ----------------------------
def load_data(path: str):
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded evaluation data: {df.shape}")
        return df
    except Exception as e:
        raise ModelEvaluationError(f"Data load failed: {e}")


# ----------------------------
# Load Model
# ----------------------------
def load_model(path: str):
    try:
        model = pickle.load(open(path, "rb"))
        logging.info("Model loaded successfully")
        return model
    except Exception as e:
        raise ModelEvaluationError(f"Model load failed: {e}")


# ----------------------------
# Validate Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, target: str):
    try:
        if target not in df.columns:
            raise ValueError("Target column missing")
        logging.info("Schema validation passed")
    except Exception as e:
        raise ModelEvaluationError(f"Schema validation failed: {e}")


# ----------------------------
# Compute Metrics
# ----------------------------
def compute_metrics(y_true, y_pred, y_prob):
    try:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "brier_score": brier_score_loss(y_true, y_prob)
        }
    except Exception as e:
        raise ModelEvaluationError(f"Metric computation failed: {e}")


# ----------------------------
# Confusion Matrix Analysis
# ----------------------------
def confusion_analysis(y_true, y_pred):
    try:
        cm = confusion_matrix(y_true, y_pred)
        return {
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1])
        }
    except Exception as e:
        raise ModelEvaluationError(f"Confusion analysis failed: {e}")


# ----------------------------
# Baseline Comparison
# ----------------------------
def baseline_metrics(y_true):
    try:
        majority_class = y_true.mode()[0]
        baseline_pred = np.full_like(y_true, majority_class)
        return {
            "accuracy": accuracy_score(y_true, baseline_pred)
        }
    except Exception as e:
        raise ModelEvaluationError(f"Baseline evaluation failed: {e}")


# ----------------------------
# Save Report
# ----------------------------
def save_report(report: dict, path: str):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(report, f, indent=4)
        logging.info("Evaluation report saved")
    except Exception as e:
        raise ModelEvaluationError(f"Saving report failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        FEATURE_PATH = "data/classification_features.csv"
        MODEL_PATH = "artifacts/classification_model.pkl"
        REPORT_PATH = "reports/classification_evaluation.json"
        TARGET = "target"

        df = load_data(FEATURE_PATH)
        validate_schema(df, TARGET)

        X = df.drop(columns=[TARGET])
        y = df[TARGET]

        model = load_model(MODEL_PATH)

        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)[:, 1]

        metrics = compute_metrics(y, y_pred, y_prob)
        confusion = confusion_analysis(y, y_pred)
        baseline = baseline_metrics(y)

        report = {
            "metrics": metrics,
            "confusion_matrix": confusion,
            "baseline_metrics": baseline
        }

        save_report(report, REPORT_PATH)
        logging.info("Classification model evaluation completed successfully")

    except ModelEvaluationError as e:
        logging.error(f"CLASSIFICATION MODEL EVALUATION FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
