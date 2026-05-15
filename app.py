import threading
from flask import Flask,request,render_template,jsonify
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from src.Pipelines.predict_pipeline import CustomData,PredictPipeline
from src.Pipelines.train_pipeline import TrainPipeline, load_training_metadata

application=Flask(__name__)

app=application

training_thread = None

def run_training_async():
    try:
        train_pipeline = TrainPipeline()
        train_pipeline.run_training()
    except Exception as e:
        print(f"Training failed: {str(e)}")

@app.route('/')
def index():
    metadata = load_training_metadata()
    return render_template('index.html', metadata=metadata)

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='GET':
        return render_template('home.html')
    else:
        data=CustomData(
            gender=request.form.get('gender'),
            race_ethnicity=request.form.get('ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            reading_score=float(request.form.get('writing_score')),
            writing_score=float(request.form.get('reading_score'))

        )
        pred_df=data.get_data_as_data_frame()
        print(pred_df)
        print("Before Prediction")

        predict_pipeline=PredictPipeline()
        print("Mid Prediction")
        results=predict_pipeline.predict(pred_df)
        print("after Prediction")
        return render_template('home.html',results=results[0])

@app.route('/retrain',methods=['POST'])
def retrain_model():
    global training_thread
    metadata = load_training_metadata()
    
    if metadata.get('status') == 'running':
        return jsonify({
            'success': False,
            'message': 'Training is already in progress',
            'metadata': metadata
        }), 400
    
    training_thread = threading.Thread(target=run_training_async, daemon=True)
    training_thread.start()
    
    return jsonify({
        'success': True,
        'message': 'Training started in background',
        'metadata': load_training_metadata()
    })

@app.route('/training_status',methods=['GET'])
def get_training_status():
    metadata = load_training_metadata()
    return jsonify(metadata)

if __name__=="__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)        

