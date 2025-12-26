import os
import yaml
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

class IngestionError(Exception):
    pass


def load_config(path: str):
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise IngestionError(f"Config load failed: {e}")


def fetch_classification_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        logging.info(f"Classification data loaded: {len(df)} rows")
        return df
    except Exception as e:
        raise IngestionError(f"Data fetch failed: {e}")


def validate_schema(df: pd.DataFrame, features: list, target: str):
    try:
        expected = set(features + [target])
        missing = expected - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        logging.info("Classification schema validation passed")
    except Exception as e:
        raise IngestionError(f"Schema validation failed: {e}")


def quality_checks(df: pd.DataFrame, target: str):
    try:
        if df.empty:
            raise ValueError("Empty dataset")
        if df[target].isnull().any():
            raise ValueError("Target contains nulls")
        if df[target].nunique() < 2:
            raise ValueError("Target has <2 classes")
        return df
    except Exception as e:
        raise IngestionError(f"Quality checks failed: {e}")


def write_data(df: pd.DataFrame, path: str):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        logging.info(f"Classification raw data written to {path}")
    except Exception as e:
        raise IngestionError(f"Write failed: {e}")


def main(config_path="params_classification.yaml"):
    try:
        config = load_config(config_path)

        raw_path = config["paths"]["raw_data"]
        features = config["schema"]["features"]
        target = config["schema"]["target"]

        df = fetch_classification_data(raw_path)
        validate_schema(df, features, target)
        df = quality_checks(df, target)

        write_data(df, raw_path)

        logging.info("Classification ingestion completed successfully")

    except IngestionError as e:
        logging.error(f"CLASSIFICATION INGESTION FAILED: {e}")
        raise


if __name__ == "__main__":
    main()
