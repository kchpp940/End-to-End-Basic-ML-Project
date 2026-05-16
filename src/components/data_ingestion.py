import os
import sys
from src.exceptions import CustomException
from src.logger import logging
import pandas as pd

from sklearn.model_selection import train_test_split

from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.config import settings


class DataIngestion:
    def __init__(self):
        settings.ensure_dirs()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df = pd.read_csv(str(settings.raw_data_path))
            logging.info('Read the dataset as dataframe')

            df.to_csv(str(settings.data_path), index=False, header=True)

            logging.info("Train test split initiated")
            train_set, test_set = train_test_split(
                df, test_size=settings.TEST_SIZE, random_state=settings.RANDOM_STATE
            )

            train_set.to_csv(str(settings.train_data_path), index=False, header=True)

            test_set.to_csv(str(settings.test_data_path), index=False, header=True)

            logging.info("Ingestion of the data is completed")

            return (
                str(settings.train_data_path),
                str(settings.test_data_path)
            )
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data, test_data)

    modeltrainer = ModelTrainer()
    print(modeltrainer.initiate_model_trainer(train_arr, test_arr))


