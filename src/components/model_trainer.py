import os
import sys
from dataclasses import dataclass

from src.exceptions import CustomException
from src.logger import logging
from src.utils import save_object
from src.training.model_evaluator import evaluate_candidate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    min_score_threshold: float = 0.6


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def _prepare_data(self, train_array, test_array):
        logging.info("Split training and test input data")
        return (
            train_array[:, :-1],
            train_array[:, -1],
            test_array[:, :-1],
            test_array[:, -1],
        )

    def _save_training_artifact(self, evaluation_result):
        if not evaluation_result.is_acceptable(
            threshold=self.model_trainer_config.min_score_threshold
        ):
            raise CustomException("No best model found")

        logging.info(f"Best found model on both training and testing dataset")

        save_object(
            file_path=self.model_trainer_config.trained_model_file_path,
            obj=evaluation_result.best_model
        )

    def initiate_model_trainer(self, train_array, test_array):
        try:
            X_train, y_train, X_test, y_test = self._prepare_data(train_array, test_array)

            evaluation_result = evaluate_candidate_models(X_train, y_train, X_test, y_test)

            self._save_training_artifact(evaluation_result)

            return evaluation_result.best_score

        except Exception as e:
            raise CustomException(e, sys)
