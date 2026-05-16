import os
import sys
from dataclasses import dataclass
from typing import Tuple

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exceptions import CustomException
from src.logger import logging


@dataclass
class TrainingResult:
    train_data_path: str
    test_data_path: str
    preprocessor_path: str
    model_path: str
    r2_score: float


class TrainPipeline:
    def __init__(self):
        pass

    def run(self) -> TrainingResult:
        try:
            logging.info("Starting training pipeline")

            logging.info("Step 1: Data Ingestion")
            data_ingestion = DataIngestion()
            train_data, test_data = data_ingestion.initiate_data_ingestion()

            logging.info("Step 2: Data Transformation")
            data_transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(
                train_data, test_data
            )

            logging.info("Step 3: Model Training")
            model_trainer = ModelTrainer()
            r2_square = model_trainer.initiate_model_trainer(train_arr, test_arr)

            result = TrainingResult(
                train_data_path=train_data,
                test_data_path=test_data,
                preprocessor_path=preprocessor_path,
                model_path=model_trainer.model_trainer_config.trained_model_file_path,
                r2_score=r2_square
            )

            logging.info(f"Training completed. R2 Score: {r2_square}")
            return result

        except Exception as e:
            logging.error(f"Training pipeline failed")
            raise CustomException(e, sys)
