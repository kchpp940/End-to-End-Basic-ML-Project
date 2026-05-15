import sys
import os
import json
from datetime import datetime

from src.exceptions import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


TRAINING_METADATA_FILE = os.path.join('artifacts', 'training_metadata.json')


def save_training_metadata(status, score=None, error=None):
    try:
        metadata = {
            'status': status,
            'score': score,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'error': error
        }
        os.makedirs(os.path.dirname(TRAINING_METADATA_FILE), exist_ok=True)
        with open(TRAINING_METADATA_FILE, 'w') as f:
            json.dump(metadata, f, indent=2)
    except Exception as e:
        logging.error(f"Failed to save training metadata: {str(e)}")


def load_training_metadata():
    try:
        if os.path.exists(TRAINING_METADATA_FILE):
            with open(TRAINING_METADATA_FILE, 'r') as f:
                return json.load(f)
    except Exception as e:
        logging.error(f"Failed to load training metadata: {str(e)}")
    return {'status': 'unknown', 'score': None, 'timestamp': None, 'error': None}


class TrainPipeline:
    def __init__(self):
        pass

    def run_training(self):
        try:
            logging.info("Starting training pipeline")
            save_training_metadata(status='running')

            logging.info("Step 1: Data Ingestion")
            data_ingestion = DataIngestion()
            train_data, test_data = data_ingestion.initiate_data_ingestion()

            logging.info("Step 2: Data Transformation")
            data_transformation = DataTransformation()
            train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data, test_data)

            logging.info("Step 3: Model Training")
            model_trainer = ModelTrainer()
            r2_score = model_trainer.initiate_model_trainer(train_arr, test_arr)

            logging.info(f"Training completed successfully with R2 score: {r2_score}")
            save_training_metadata(status='completed', score=r2_score)

            return r2_score

        except Exception as e:
            logging.error(f"Training pipeline failed: {str(e)}")
            save_training_metadata(status='failed', error=str(e))
            raise CustomException(e, sys)
