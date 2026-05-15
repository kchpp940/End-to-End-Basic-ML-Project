import os
import sys
from src.exceptions import CustomException
from src.logger import logging
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass

from src.components.data_transformation import DataTransformation
from src.components.data_transformation import DataTransformationConfig

from src.components.model_trainer import ModelTrainerConfig
from src.components.model_trainer import ModelTrainer
@dataclass
class DataIngestionConfig:
    train_data_path: str=os.path.join('artifacts',"train.csv")
    test_data_path: str=os.path.join('artifacts',"test.csv")
    raw_data_path: str=os.path.join('artifacts',"data.csv")

class DataIngestion:
    def __init__(self):
        self.ingestion_config=DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df=pd.read_csv('data/stud.csv')
            logging.info('Read the dataset as dataframe')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)

            test_size = 0.2
            logging.info(f"Train test split initiated with test_size={test_size}")
            train_set,test_set=train_test_split(df,test_size=test_size,random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)

            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)

            logging.info("Ingestion of the data is completed")

            dataset_info = {
                "total_samples": len(df),
                "train_samples": len(train_set),
                "test_samples": len(test_set),
                "split_ratio": f"{int((1-test_size)*100)}/{int(test_size*100)}",
                "test_size": test_size
            }

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
                dataset_info
            )
        except Exception as e:
            raise CustomException(e,sys)
        
if __name__=="__main__":
    obj=DataIngestion()
    train_data,test_data,dataset_info=obj.initiate_data_ingestion()

    data_transformation=DataTransformation()
    train_arr,test_arr,preprocessor_path=data_transformation.initiate_data_transformation(train_data,test_data)

    artifact_paths = {
        "train_data": train_data,
        "test_data": test_data,
        "preprocessor": preprocessor_path
    }

    modeltrainer=ModelTrainer()
    r2_score = modeltrainer.initiate_model_trainer(
        train_arr,
        test_arr,
        dataset_size=dataset_info["total_samples"],
        train_test_split_ratio=dataset_info["split_ratio"],
        artifact_paths=artifact_paths
    )
    print(f"Model R2 Score: {r2_score}")


