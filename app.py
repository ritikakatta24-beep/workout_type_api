from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)  

try:
    model = joblib.load("best_clf_pipeline.joblib")
    model_loaded = True
    print("✅ Model loaded successfully!")
except Exception as e:
    model_loaded = False
    print(" Error loading model:", e)


@app.route("/", methods=["GET"])
def home():
    return "Workout Type Prediction API is running!"


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if model_loaded else "error",
        "model_loaded": model_loaded
    }), 200 if model_loaded else 500


@app.route("/predict_workout_type", methods=["POST"])
def predict_workout_type():
    if not model_loaded:
        return jsonify({"error": "Model not loaded."}), 500

    data = request.get_json()
    if not data:
        return jsonify({"error": "Missing JSON body"}), 400


    X = pd.DataFrame([data])

    try:
        prediction = model.predict(X)
        return jsonify({"workout_type": str(prediction[0])}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
