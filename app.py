from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model + scaler
model = joblib.load('best_model.pkl')
scaler = joblib.load('scaler.pkl')

# Optional (recommended)
try:
    features = joblib.load('features.pkl')
except:
    features = None

@app.route('/')
def home():
    return render_template('index.html', features=features)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        values = [float(x) for x in request.form.values()]
        
        data = np.array(values).reshape(1, -1)
        data = scaler.transform(data)
        
        prediction = model.predict(data)[0]

        return render_template('index.html',
                               prediction_text=f"Prediction: {prediction}",
                               features=features)
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)