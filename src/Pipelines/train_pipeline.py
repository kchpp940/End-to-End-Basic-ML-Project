import sys

from src.artifact_check import (
    pre_training_check,
    post_training_check,
    get_training_baseline_time,
)
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exceptions import CustomException
from src.logger import logging


class TrainPipeline:
    def __init__(self):
        pass

    def run(self):
        try:
            logging.info("开始训练流程")

            pre_check_result = pre_training_check()
            pre_check_result.raise_if_failed()

            baseline_time = get_training_baseline_time()
            logging.info(f"训练开始时间基准: {baseline_time}")

            logging.info("步骤1: 数据摄取")
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

            logging.info("步骤2: 数据转换")
            data_transformation = DataTransformation()
            train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
                train_data_path, test_data_path
            )

            logging.info("步骤3: 模型训练")
            model_trainer = ModelTrainer()
            r2_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
            logging.info(f"模型训练完成，R2 分数: {r2_score}")

            post_check_result = post_training_check(baseline_time=baseline_time)
            post_check_result.raise_if_failed()

            logging.info("训练流程全部完成")
            return r2_score

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run()
