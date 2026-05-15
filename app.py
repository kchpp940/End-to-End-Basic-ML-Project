from flask import Flask,request,render_template,jsonify
import numpy as np
import pandas as pd
import os

from sklearn.preprocessing import StandardScaler
from src.Pipelines.predict_pipeline import CustomData,PredictPipeline
from src.exceptions import CustomException

application=Flask(__name__)

app=application

def check_artifacts_status():
    model_path = os.path.join("artifacts", "model.pkl")
    preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
    return {
        "model_exists": os.path.exists(model_path),
        "preprocessor_exists": os.path.exists(preprocessor_path),
        "model_path": model_path,
        "preprocessor_path": preprocessor_path
    }

def build_response(input_features=None, prediction=None, error=None, status_code=200):
    response = {
        "success": error is None,
        "input_features": input_features,
        "prediction": prediction,
        "error": error,
        "artifacts": check_artifacts_status()
    }
    return jsonify(response), status_code

def create_custom_data(gender, ethnicity, parental_level_of_education, lunch, test_preparation_course, reading_score_val, writing_score_val):
    return CustomData(
        gender=gender,
        race_ethnicity=ethnicity,
        parental_level_of_education=parental_level_of_education,
        lunch=lunch,
        test_preparation_course=test_preparation_course,
        reading_score=float(reading_score_val),
        writing_score=float(writing_score_val)
    )

@app.route('/')
def index():
    return render_template('index.html') 

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='GET':
        return render_template('home.html')
    
    if request.is_json:
        try:
            json_data = request.get_json()
            data = create_custom_data(
                gender=json_data.get('gender'),
                ethnicity=json_data.get('ethnicity'),
                parental_level_of_education=json_data.get('parental_level_of_education'),
                lunch=json_data.get('lunch'),
                test_preparation_course=json_data.get('test_preparation_course'),
                reading_score_val=json_data.get('reading_score'),
                writing_score_val=json_data.get('writing_score')
            )
            pred_df = data.get_data_as_data_frame()
            input_features = pred_df.to_dict(orient='records')[0]
            
            artifacts_status = check_artifacts_status()
            if not artifacts_status['model_exists'] or not artifacts_status['preprocessor_exists']:
                missing = []
                if not artifacts_status['model_exists']:
                    missing.append(artifacts_status['model_path'])
                if not artifacts_status['preprocessor_exists']:
                    missing.append(artifacts_status['preprocessor_path'])
                return build_response(
                    input_features=input_features,
                    error=f"Model artifacts missing: {', '.join(missing)}",
                    status_code=500
                )
            
            predict_pipeline = PredictPipeline()
            results = predict_pipeline.predict(pred_df)
            
            return build_response(
                input_features=input_features,
                prediction=float(results[0])
            )
        except Exception as e:
            return build_response(
                error=str(e),
                status_code=400
            )
    else:
        data=create_custom_data(
            gender=request.form.get('gender'),
            ethnicity=request.form.get('ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            reading_score_val=request.form.get('reading_score'),
            writing_score_val=request.form.get('writing_score')
        )
        pred_df=data.get_data_as_data_frame()
        print(pred_df)
        print("Before Prediction")

        predict_pipeline=PredictPipeline()
        print("Mid Prediction")
        results=predict_pipeline.predict(pred_df)
        print("after Prediction")
        return render_template('home.html',results=results[0])
    

if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True)        
