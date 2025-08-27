
import os
from flask import Flask, render_template, request, jsonify, url_for, redirect
from flask_cors import CORS
import numpy as np
import pickle
import cv2

# --- Config ---
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
NORMALIZE = os.getenv("NORMALIZE", "1") == "1"  # divide by 255
USE_GRAYSCALE = os.getenv("USE_GRAYSCALE", "0") == "1"  # convert to gray before resizing

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

# --- Load model (.pkl) ---
MODEL_PATH = os.getenv("MODEL_PATH", "brain_tumor_model.pkl")
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    # Defer crash to first request with helpful message
    model = None
    model_load_error = str(e)
else:
    model_load_error = None

def preprocess_image(filepath):
    """Read and preprocess uploaded image; returns (X, preview_img_path)."""
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError("Failed to read the image. Unsupported format or corrupted file.")
    if USE_GRAYSCALE:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        # expand channel for models expecting 3D HxW: add axis to be (H, W, 1)
        img = np.expand_dims(img, axis=-1)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img = img.astype(np.float32)
    if NORMALIZE:
        img /= 255.0

    # For scikit-learn style .pkl models trained on flattened pixels
    X = img.reshape(1, -1)  # shape (1, IMAGE_SIZE*IMAGE_SIZE*C)

    return X

def predict_proba_safe(X):
    """Return probability of positive class if available, else a score normalized to [0,1]."""
    # Try scikit-learn predict_proba
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba is not None and proba.ndim == 2:
            if proba.shape[1] == 1:
                # Some regressors return single prob; treat as positive class prob
                return float(proba[0][0])
            elif proba.shape[1] >= 2:
                # assume class 1 is 'tumor'
                return float(proba[0][1])
    # Try decision_function -> map to 0..1 via logistic
    if hasattr(model, "decision_function"):
        score = model.decision_function(X).astype(np.float32)
        # logistic mapping
        prob = 1.0 / (1.0 + np.exp(-score))
        return float(np.clip(prob[0], 0.0, 1.0))
    # Fallback to predict (0/1)
    if hasattr(model, "predict"):
        pred = model.predict(X)
        return float(np.clip(pred[0], 0.0, 1.0))
    raise RuntimeError("Model does not support predict_proba / decision_function / predict.")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None, probability=None, image_url=None, error=None)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("index.html", error=f"Model failed to load: {model_load_error}")

    if "image" not in request.files:
        return render_template("index.html", error="No file part in the request.")
    file = request.files["image"]
    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    # Save upload
    safe_name = file.filename.replace("..", "").replace("/", "_")
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(save_path)

    try:
        X = preprocess_image(save_path)
        prob_tumor = predict_proba_safe(X)  # 0..1
        label = "Tumor Detected" if prob_tumor >= 0.5 else "No Tumor"
        percent = f"{prob_tumor*100:.2f}%"
        return render_template(
            "index.html",
            result=label,
            probability=percent,
            image_url=url_for("static", filename=f"uploads/{safe_name}"),
            error=None,
        )
    except Exception as e:
        return render_template("index.html", error=f"Prediction error: {e}")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: returns { label, probability }"""
    if model is None:
        return jsonify({"error": f"Model failed to load: {model_load_error}"}), 500

    if "image" not in request.files:
        return jsonify({"error": "Missing file field 'image'."}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    safe_name = file.filename.replace("..", "").replace("/", "_")
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(save_path)

    try:
        X = preprocess_image(save_path)
        prob_tumor = predict_proba_safe(X)
        label = "tumor" if prob_tumor >= 0.5 else "no_tumor"
        return jsonify({
            "label": label,
            "probability": prob_tumor
        })
    except Exception as e:
        return jsonify({"error": f"Prediction error: {e}"}), 500

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
