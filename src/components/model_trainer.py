# Hyper parameter tuning and model training by finding the best model

import os
import sys
from dataclasses import dataclass

from sklearn.metrics import r2_score

from src.exceptions import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models
from src.config_loader import ModelConfigLoader


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self, config_path: str = None):
        self.model_trainer_config = ModelTrainerConfig()
        self.config_loader = ModelConfigLoader(config_path)
        self.models = self.config_loader.get_enabled_models()
        self.params = self.config_loader.get_params_grid()
        self.training_config = self.config_loader.get_training_config()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=self.models,
                param=self.params,
                cv_folds=self.training_config["cv_folds"]
            )

            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = self.models[best_model_name]

            if best_model_score < self.training_config["min_score_threshold"]:
                raise CustomException(
                    f"No best model found. Best score {best_model_score:.4f} below threshold {self.training_config['min_score_threshold']}"
                )
            logging.info(f"Best found model: {best_model_name} with score: {best_model_score:.4f}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            r2_square = r2_score(y_test, predicted)
            return r2_square

        except Exception as e:
            raise CustomException(e, sys)