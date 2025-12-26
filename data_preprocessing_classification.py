import os
import pickle
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class PreprocessingError(Exception):
    pass


# ----------------------------
# Load Data
# ----------------------------
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded classification data: {df.shape}")
        return df
    except Exception as e:
        raise PreprocessingError(f"Data loading failed: {e}")


# ----------------------------
# Validate Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, features: list, target: str):
    try:
        expected = set(features + [target])
        missing = expected - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        logging.info("Classification schema validation passed")
    except Exception as e:
        raise PreprocessingError(f"Schema validation failed: {e}")


# ----------------------------
# Target Validation
# ----------------------------
def validate_target(df: pd.DataFrame, target: str):
    try:
        if df[target].isnull().any():
            raise ValueError("Target contains nulls")
        if df[target].nunique() < 2:
            raise ValueError("Target has less than 2 classes")
        logging.info("Target validation passed")
    except Exception as e:
        raise PreprocessingError(f"Target validation failed: {e}")


# ----------------------------
# Train / Inference Split
# ----------------------------
def split_features_target(df: pd.DataFrame, target: str):
    try:
        X = df.drop(columns=[target])
        y = df[target]
        return X, y
    except Exception as e:
        raise PreprocessingError(f"Feature-target split failed: {e}")


# ----------------------------
# Preprocessing Pipeline
# ----------------------------
def build_preprocessor(numeric_cols: list, categorical_cols: list):
    try:
        numeric_pipeline = Pipeline([
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        preprocessor = ColumnTransformer([
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols)
        ])

        return preprocessor
    except Exception as e:
        raise PreprocessingError(f"Preprocessor build failed: {e}")


# ----------------------------
# Fit / Transform
# ----------------------------
def preprocess_data(X: pd.DataFrame, preprocessor, artifact_path: str, training=True):
    try:
        os.makedirs(artifact_path, exist_ok=True)
        artifact_file = os.path.join(artifact_path, "preprocessor.pkl")

        if training:
            X_processed = preprocessor.fit_transform(X)
            pickle.dump(preprocessor, open(artifact_file, "wb"))
            logging.info("Preprocessor fitted and saved")
        else:
            preprocessor = pickle.load(open(artifact_file, "rb"))
            X_processed = preprocessor.transform(X)
            logging.info("Preprocessor loaded and applied")

        return X_processed
    except Exception as e:
        raise PreprocessingError(f"Preprocessing failed: {e}")


# ----------------------------
# Save Output
# ----------------------------
def save_processed_data(X, y, output_path: str):
    try:
        df_out = pd.DataFrame(X)
        df_out["target"] = y.values
        df_out.to_csv(output_path, index=False)
        logging.info(f"Processed classification data saved to {output_path}")
    except Exception as e:
        raise PreprocessingError(f"Saving processed data failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/classification_raw.csv"
        OUTPUT_PATH = "data/classification_processed.csv"
        ARTIFACT_PATH = "artifacts"

        FEATURES = ["age", "income", "credit_score", "employed"]
        TARGET = "target"
        NUMERIC_COLS = ["age", "income", "credit_score"]
        CATEGORICAL_COLS = ["employed"]

        df = load_data(INPUT_PATH)
        validate_schema(df, FEATURES, TARGET)
        validate_target(df, TARGET)

        X, y = split_features_target(df, TARGET)

        preprocessor = build_preprocessor(NUMERIC_COLS, CATEGORICAL_COLS)

        X_processed = preprocess_data(X, preprocessor, ARTIFACT_PATH, training=True)

        save_processed_data(X_processed, y, OUTPUT_PATH)

        logging.info("Classification preprocessing pipeline completed successfully")

    except PreprocessingError as e:
        logging.error(f"CLASSIFICATION PREPROCESSING FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
