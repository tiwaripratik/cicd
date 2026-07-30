import os
from flask import Flask, request, jsonify
import joblib
import numpy as np
 
app = Flask(__name__)
 
# Load the trained model and its class-name mapping once, when the process starts - not inside predict(), which would reload the file from disk on every single request.
saved = joblib.load("iris_model.pkl")
model = saved["model"]
target_names = saved["target_names"]
  
@app.route("/")
def home():
    """Simple health-check endpoint."""
    return "Iris Classifier API is Running!"
  
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
 
    # Reject requests with no JSON body, or no "features" key, before touching the model.
    if not data or "features" not in data:
        return jsonify({"error": "Exactly 4 numerical features are required"}), 400
 
    features = data["features"]
 
    # The model was trained on exactly 4 numeric features (sepal length/width, petal length/width) - reject anything else with a clear message rather than letting the model raise a confusing internal error.
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "Exactly 4 numerical features are required"}), 400
 
    try:
        features = [float(f) for f in features]
    except (TypeError, ValueError):
        return jsonify({"error": "Exactly 4 numerical features are required"}), 400
 
    prediction_index = model.predict(np.array([features]))[0]
    species = target_names[prediction_index]
 
    return jsonify({"prediction": species})
  
if __name__ == "__main__":
    # Render (and most cloud hosts) assign the port to listen on via the PORT environment variable at runtime; it is not fixed in advance. Falling back to 5000 keeps this working for local development too.
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
