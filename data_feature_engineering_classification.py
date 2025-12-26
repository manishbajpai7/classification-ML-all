import os
import logging
import pickle
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class FeatureEngineeringError(Exception):
    pass


# ----------------------------
# Load Preprocessed Data
# ----------------------------
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded preprocessed classification data: {df.shape}")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Load failed: {e}")


# ----------------------------
# Validate Schema
# ----------------------------
def validate_schema(df: pd.DataFrame, target: str):
    try:
        if target not in df.columns:
            raise ValueError("Target column missing")
        logging.info("Classification feature schema validated")
    except Exception as e:
        raise FeatureEngineeringError(f"Schema validation failed: {e}")


# ----------------------------
# Interaction Features
# ----------------------------
def interaction_features(df: pd.DataFrame, cols: list):
    try:
        df = df.copy()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                df[f"{cols[i]}_x_{cols[j]}"] = df[cols[i]] * df[cols[j]]
        logging.info("Interaction features created")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Interaction feature failed: {e}")


# ----------------------------
# Polynomial Features (Controlled)
# ----------------------------
def polynomial_features(df: pd.DataFrame, cols: list):
    try:
        df = df.copy()
        for col in cols:
            df[f"{col}_sq"] = df[col] ** 2
        logging.info("Polynomial features created")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Polynomial feature failed: {e}")


# ----------------------------
# Feature Selection (Correlation-Based)
# ----------------------------
def remove_correlated_features(df: pd.DataFrame, threshold=0.9):
    try:
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop_cols = [col for col in upper.columns if any(upper[col] > threshold)]
        df = df.drop(columns=drop_cols)
        logging.info(f"Removed correlated features: {drop_cols}")
        return df
    except Exception as e:
        raise FeatureEngineeringError(f"Correlation pruning failed: {e}")


# ----------------------------
# Save Feature Metadata
# ----------------------------
def save_feature_metadata(features: list, artifact_path: str):
    try:
        os.makedirs(artifact_path, exist_ok=True)
        path = os.path.join(artifact_path, "classification_features.pkl")
        pickle.dump(features, open(path, "wb"))
        logging.info("Classification feature metadata saved")
    except Exception as e:
        raise FeatureEngineeringError(f"Saving metadata failed: {e}")


# ----------------------------
# Save Engineered Dataset
# ----------------------------
def save_features(df: pd.DataFrame, output_path: str):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logging.info(f"Classification features saved to {output_path}")
    except Exception as e:
        raise FeatureEngineeringError(f"Saving features failed: {e}")


# ----------------------------
# Main
# ----------------------------
def main():
    try:
        INPUT_PATH = "data/classification_processed.csv"
        OUTPUT_PATH = "data/classification_features.csv"
        ARTIFACT_PATH = "artifacts"

        TARGET = "target"

        df = load_data(INPUT_PATH)
        validate_schema(df, TARGET)

        feature_cols = [c for c in df.columns if c != TARGET]

        df = interaction_features(df, feature_cols)
        df = polynomial_features(df, feature_cols)
        df = remove_correlated_features(df)

        save_feature_metadata(df.columns.tolist(), ARTIFACT_PATH)
        save_features(df, OUTPUT_PATH)

        logging.info("Classification feature engineering completed successfully")

    except FeatureEngineeringError as e:
        logging.error(f"CLASSIFICATION FEATURE ENGINEERING FAILED: {e}")
        raise


if __name__ == "__main__":
    main()

