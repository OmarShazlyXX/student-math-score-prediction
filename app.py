from flask import Flask, request, render_template
from src.pipelines.prediction_pipeline import CustomData, PredictionPipeline

application = Flask(__name__)

app = application

# Home route - renders the prediction form
@app.route('/')
def index():
    return render_template('home.html')

# Prediction route - handles form submission and returns prediction
@app.route('/predict', methods=['POST'])
def predict_datapoint():
    try:
        # Get form data
        data = CustomData(
            gender=request.form.get('gender'),
            race_ethnicity=request.form.get('ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            reading_score=float(request.form.get('reading_score')),
            writing_score=float(request.form.get('writing_score'))
        )
        
        # Convert to dataframe and predict
        pred_df = data.get_data_as_dataframe()
        predict_pipeline = PredictionPipeline()
        results = predict_pipeline.predict(pred_df)
        
        return render_template('home.html', results=results[0])
    except Exception as e:
        return render_template('home.html', results=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)