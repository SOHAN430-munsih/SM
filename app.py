
from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    model = None

@app.route("/")
def home():
    return "✅ Web App is Live! Use /form or /predict."

@app.route("/form", methods=["GET"])
def form():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = request.form.get("feature") or request.json.get("feature")
        values = np.array([float(x) for x in features.split(",")]).reshape(1, -1)
        prediction = model.predict(values)[0] if model else "Model not loaded"
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run()
