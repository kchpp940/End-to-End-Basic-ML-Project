from src.Pipelines.predict_pipeline import PredictPipeline, CustomData


def run_prediction(
    gender: str,
    race_ethnicity: str,
    parental_level_of_education: str,
    lunch: str,
    test_preparation_course: str,
    reading_score: int,
    writing_score: int,
) -> float:
    data = CustomData(
        gender=gender,
        race_ethnicity=race_ethnicity,
        parental_level_of_education=parental_level_of_education,
        lunch=lunch,
        test_preparation_course=test_preparation_course,
        reading_score=reading_score,
        writing_score=writing_score,
    )
    pipeline = PredictPipeline()
    prediction = pipeline.predict(data.get_data_as_data_frame())
    return float(prediction[0])
