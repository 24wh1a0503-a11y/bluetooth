import joblib
import numpy as np

# Load model and scaler
model = joblib.load('best_model.pkl')
scaler = joblib.load('scaler.pkl')

# ✅ MUST match training features count (example: 13)
sample = [10, 2000, 3, 5, 7, 1, 0, 4, 2, 6, 8, 9, 11]

# Convert to array
sample = np.array(sample).reshape(1, -1)

# Scale
sample = scaler.transform(sample)

# Predict
prediction = model.predict(sample)

print("Prediction:", prediction)