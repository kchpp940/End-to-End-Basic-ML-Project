from flask import Flask, request, render_template
from src.services.prediction_service import PredictionService

application = Flask(__name__)

app = application

prediction_service = PredictionService()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')

    result = prediction_service.predict_from_form(request.form)
    return render_template(
        'home.html',
        results=result.value if result.success else None,
        error=result.error_message if not result.success else None,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
