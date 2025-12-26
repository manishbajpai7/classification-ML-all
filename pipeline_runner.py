import logging

from config_loader_classification import load_classification_config

import data_ingestion_classification
import data_preprocessing_classification
import data_feature_engineering_classification
import data_model_training_classification
import model_evaluation_classification
import os
import logging

def setup_logging():
    log_file = "logs/pipeline.log"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True   
    )


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main():
    setup_logging()
    logging.info("Starting CLASSIFICATION ML pipeline")

    config = load_classification_config("params_classification.yaml")

    data_ingestion_classification.main("params_classification.yaml")
    data_preprocessing_classification.main()
    data_feature_engineering_classification.main()
    data_model_training_classification.main()
    model_evaluation_classification.main()

    logging.info("CLASSIFICATION ML pipeline completed successfully")


if __name__ == "__main__":
    main()
