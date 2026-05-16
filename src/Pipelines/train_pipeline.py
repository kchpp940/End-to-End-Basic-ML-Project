import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional

from src.exceptions import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


@dataclass
class TrainingConfig:
    data_file_path: str = os.path.join("data", "stud.csv")
    test_size: float = 0.2
    random_state: int = 42
    min_model_score: float = 0.6


@dataclass
class TrainingResult:
    model_score: float
    train_data_path: str
    test_data_path: str
    preprocessor_path: str
    model_path: str


class TrainingPipeline:
    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()

    def run(self) -> TrainingResult:
        try:
            logging.info("Starting training pipeline")

            logging.info("Step 1: Data ingestion")
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion(
                test_size=self.config.test_size,
                random_state=self.config.random_state,
            )

            logging.info("Step 2: Data transformation")
            data_transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path, test_data_path
                )
            )

            logging.info("Step 3: Model training")
            model_trainer = ModelTrainer()
            model_score, model_path = model_trainer.initiate_model_trainer(train_arr, test_arr)

            if model_score < self.config.min_model_score:
                raise CustomException(
                    f"Model score {model_score} below threshold {self.config.min_model_score}",
                    sys,
                )

            result = TrainingResult(
                model_score=model_score,
                train_data_path=train_data_path,
                test_data_path=test_data_path,
                preprocessor_path=preprocessor_path,
                model_path=model_path,
            )

            logging.info(f"Training completed. Best model score: {model_score}")
            return result

        except Exception as e:
            logging.error(f"Training pipeline failed: {str(e)}")
            raise CustomException(e, sys)



