from flask import Flask,request,render_template
import numpy as np
import pandas as pd
import io

from sklearn.preprocessing import StandardScaler
from src.Pipelines.predict_pipeline import CustomData,PredictPipeline,BatchPredictPipeline
from src.Pipelines.feature_schema import get_schema_info

application=Flask(__name__)

app=application

@app.route('/')
def index():
    return render_template('index.html') 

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

@app.route('/batchpredict', methods=['GET', 'POST'])
def batch_predict():
    schema = get_schema_info()

    if request.method == 'GET':
        return render_template('batch.html', schema=schema, result=None)
    else:
        if 'file' not in request.files:
            return render_template('batch.html', schema=schema, result={
                'success': False,
                'error_message': '未找到上传的文件'
            })
        
        file = request.files['file']
        if file.filename == '':
            return render_template('batch.html', schema=schema, result={
                'success': False,
                'error_message': '未选择文件'
            })
        
        if not file.filename.endswith('.csv'):
            return render_template('batch.html', schema=schema, result={
                'success': False,
                'error_message': '请上传 CSV 格式的文件'
            })
        
        try:
            stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
            df = pd.read_csv(stream)

            batch_pipeline = BatchPredictPipeline()
            result = batch_pipeline.predict_batch(df)

            return render_template('batch.html', schema=schema, result=result)
            
        except Exception as e:
            return render_template('batch.html', schema=schema, result={
                'success': False,
                'error_message': f'文件处理失败: {str(e)}'
            })

if __name__=="__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)        

