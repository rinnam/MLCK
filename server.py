from flask import Flask, request, jsonify
from flask_cors import CORS

import os
import base64
import cv2
import joblib
import numpy as np

from io import BytesIO
from PIL import Image
from skimage.feature import hog

app = Flask(__name__)
CORS(app)

# =========================
# CONFIG
# =========================

MODEL_DIR = "trained_models_new2"

MODEL_FILES = {
    "svm_rbf": "SVM_(RBF)_hog_pca.pkl",
    # "svm_linear": "SVM_(Linear)_hog_pca.pkl",
    # "random_forest": "random_forest_hog_pca.pkl",
    # "logistic_regression": "Logistic_Regression_hog_pca.pkl",
    # "knn": "KNN_hog_pca.pkl",
    # "naive_bayes": "Naive_Bayes_hog_pca.pkl",
    # "xgboost": "XGBoost_hog_pca.pkl",
}

# cv2.resize dùng thứ tự: (width, height)
IMG_SIZE = (64, 63)

# =========================
# LOAD MODELS
# =========================

models = {}
label_encoder = None

for model_name, file_name in MODEL_FILES.items():
    path = os.path.join(MODEL_DIR, file_name)

    if not os.path.exists(path):
        print(f"⚠️ Bỏ qua {model_name}, không thấy file: {path}")
        continue

    checkpoint = joblib.load(path)

    models[model_name] = checkpoint["model"]

    if label_encoder is None:
        label_encoder = checkpoint["label_encoder"]

    print(f"✅ Loaded: {model_name}")

if len(models) == 0:
    raise RuntimeError("Không load được model nào trong trained_models_new2/")

print("Tổng model đã load:", len(models))


# =========================
# PREPROCESS
# =========================

def preprocess(img):
    """
    Resize ảnh về đúng kích thước lúc train: 64x63.
    Không dùng Otsu nếu lúc train không dùng Otsu.
    """
    img = cv2.resize(img, IMG_SIZE)
    return img


def extract_hog(img):
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )


def softmax(x):
    x = np.array(x)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def get_top5(model, feature):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature)[0]

    elif hasattr(model, "decision_function"):
        scores = model.decision_function(feature)[0]
        probs = softmax(scores)

    else:
        pred = model.predict(feature)[0]
        probs = np.zeros(len(label_encoder.classes_))
        probs[pred] = 1.0

    top5_idx = np.argsort(probs)[::-1][:5]

    results = []

    for idx in top5_idx:
        kanji = label_encoder.inverse_transform([idx])[0]

        results.append({
            "kanji": kanji,
            "confidence": float(probs[idx])
        })

    return results


# =========================
# API
# =========================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Kanji HOG ML API is running",
        "models_loaded": list(models.keys())
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({
                "success": False,
                "error": "Thiếu field image"
            }), 400

        image_base64 = data["image"]

        if "," in image_base64:
            image_base64 = image_base64.split(",")[1]

        image_data = base64.b64decode(image_base64)

        image = Image.open(BytesIO(image_data)).convert("L")
        img = np.array(image)

        img = preprocess(img)

        feature = extract_hog(img)
        feature = feature.reshape(1, -1)

        all_results = {}

        for model_name, model in models.items():
            all_results[model_name] = get_top5(model, feature)

        return jsonify({
            "success": True,
            "image_shape": list(img.shape),
            "feature_shape": int(feature.shape[1]),
            "results": all_results
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )