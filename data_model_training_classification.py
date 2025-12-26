import os
import logging
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class ModelTrainingError(Exception):
    pass


# ----------------------------
# Load Data
# ----------------------------
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded classification feature data: {df.shape}")
        return df
    except Exception as e:
        raise ModelTrainingError(f"Data load failed: {e}")


# ----------------------------
# Validate Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, target: str):
    try:
        if target not in df.columns:
            raise ValueError("Target column missing")
        if df[target].isnull().any():
            raise ValueError("Target contains nulls")
        logging.info("Classification schema validated")
    except Exception as e:
        raise ModelTrainingError(f"Schema validation failed: {e}")


# ----------------------------
# Train / Validation Split
# ----------------------------
def split_data(df: pd.DataFrame, target: str):
    try:
        X = df.drop(columns=[target])
        y = df[target]

        return train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    except Exception as e:
        raise ModelTrainingError(f"Data split failed: {e}")


# ----------------------------
# Model Factory
# ----------------------------
def get_model():
    try:
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )
    except Exception as e:
        raise ModelTrainingError(f"Model creation failed: {e}")


# ----------------------------
# Train Model
# ----------------------------
def train_model(model, X_train, y_train):
    try:
        model.fit(X_train, y_train)
        logging.info("Classification model trained")
        return model
    except Exception as e:
        raise ModelTrainingError(f"Training failed: {e}")


# ----------------------------
# Evaluate Model
# ----------------------------
def evaluate_model(model, X_val, y_val):
    try:
        preds = model.predict(X_val)
        probs = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, preds),
            "precision": precision_score(y_val, preds),
            "recall": recall_score(y_val, preds),
            "f1": f1_score(y_val, preds),
            "roc_auc": roc_auc_score(y_val, probs)
        }

        logging.info(f"Evaluation metrics: {metrics}")
        return metrics
    except Exception as e:
        raise ModelTrainingError(f"Evaluation failed: {e}")


# ----------------------------
# Save Model
# ----------------------------
def save_model(model, artifact_path: str):
    try:
        os.makedirs(artifact_path, exist_ok=True)
        path = os.path.join(artifact_path, "classification_model.pkl")
        pickle.dump(model, open(path, "wb"))
        logging.info("Classification model saved")
    except Exception as e:
        raise ModelTrainingError(f"Model save failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/classification_features.csv"
        ARTIFACT_PATH = "artifacts"
        TARGET = "target"

        df = load_data(INPUT_PATH)
        validate_schema(df, TARGET)

        X_train, X_val, y_train, y_val = split_data(df, TARGET)

        model = get_model()
        model = train_model(model, X_train, y_train)
        evaluate_model(model, X_val, y_val)
        save_model(model, ARTIFACT_PATH)

        logging.info("Classification model training completed successfully")

    except ModelTrainingError as e:
        logging.error(f"CLASSIFICATION MODEL TRAINING FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
