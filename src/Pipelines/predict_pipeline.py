import sys
import os
import pandas as pd
from src.exceptions import CustomException
from src.utils import load_object
from src.Pipelines.feature_schema import FEATURE_ORDER, get_schema_info
from src.Pipelines.batch_validator import BatchDataValidator


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join('artifacts', 'proprocessor.pkl')
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            data_scaled = preprocessor.transform(features)
            preds = model.predict(data_scaled)
            return preds

        except Exception as e:
            raise CustomException(e, sys)


class BatchPredictPipeline:
    def __init__(self):
        self.predict_pipeline = PredictPipeline()
        self.order = FEATURE_ORDER

    def get_schema_info(self):
        return get_schema_info()

    def predict_batch(self, df):
        try:
            validator = BatchDataValidator(df)
            all_results = validator.validate()
            valid_df = validator.get_valid_data()

            predictions = {}
            if not valid_df.empty:
                preds = self.predict_pipeline.predict(valid_df)
                for idx, (df_idx, _) in enumerate(valid_df.iterrows()):
                    predictions[df_idx] = round(float(preds[idx]), 2)

            unified_results = []
            for idx, row_result in enumerate(all_results):
                unified_row = {
                    'row': row_result['row'],
                    'is_valid': row_result['is_valid'],
                    'data': row_result['data'],
                    'field_errors': row_result['field_errors'],
                    'error_summary': row_result['error_summary'],
                    'predicted_math_score': predictions.get(idx)
                }
                unified_results.append(unified_row)

            error_count = sum(1 for r in unified_results if not r['is_valid'])
            return {
                'success': True,
                'schema': self.get_schema_info(),
                'total_rows': len(df),
                'valid_rows': len(df) - error_count,
                'error_rows': error_count,
                'results': unified_results
            }

        except Exception as e:
            return {
                'success': False,
                'error_message': str(e)
            }


class CustomData:
    def __init__(self,
                 gender: str,
                 race_ethnicity: str,
                 parental_level_of_education,
                 lunch: str,
                 test_preparation_course: str,
                 reading_score: int,
                 writing_score: int):

        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)
