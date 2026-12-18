import logging
import os
import threading

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "EfficientNetB0_Final.tflite")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024
IMG_SIZE = (224, 224)
CLASS_NAMES = [
    "Battery", "Cardboard", "Glass", "Metal", "Non-Waste",
    "Organic", "Paper", "Plastic", "Textile",
]

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

interpreter = None
input_details = None
output_details = None
predict_lock = threading.Lock()

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    interpreter = Interpreter(model_path=MODEL_PATH, num_threads=1)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    output_classes = output_details[0]["shape"][-1]
    if output_classes != len(CLASS_NAMES):
        raise ValueError("Model output classes do not match CLASS_NAMES.")
    logger.info("TFLite model loaded. Input=%s Output=%s",
                input_details[0]["shape"], output_details[0]["shape"])
except Exception:
    logger.exception("TFLite model loading failed")
    interpreter = None


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_file):
    image = Image.open(image_file).convert("RGB").resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32)
    # Do not divide by 255. EfficientNetB0 already has internal rescaling.
    return np.expand_dims(image_array, axis=0)


@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "success",
                    "message": "Waste Classification API is running!"}), 200


@app.route("/health", methods=["GET"])
def health():
    if interpreter is None:
        return jsonify({"status": "error",
                        "message": "AI model is not loaded."}), 503
    return jsonify({"status": "success", "message": "AI model is ready.",
                    "model": "EfficientNetB0 TFLite",
                    "classes": len(CLASS_NAMES)}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if interpreter is None:
        return jsonify({"status": "error",
                        "message": "AI model is not available."}), 503
    if "image" not in request.files:
        return jsonify({"status": "error",
                        "message": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"status": "error",
                        "message": "No image selected."}), 400
    if not allowed_file(file.filename):
        return jsonify({"status": "error",
                        "message": "Invalid image format."}), 400

    try:
        image_array = preprocess_image(file.stream)
        with predict_lock:
            interpreter.set_tensor(input_details[0]["index"], image_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details[0]["index"])[0]

        predicted_index = int(np.argmax(predictions))
        category = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index] * 100)
        logger.info("Prediction: %s | Confidence: %.2f%%", category, confidence)
        return jsonify({"status": "success", "category": category,
                        "confidence": round(confidence, 2)}), 200
    except (UnidentifiedImageError, OSError):
        return jsonify({"status": "error",
                        "message": "Invalid or corrupted image."}), 400
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"status": "error",
                        "message": "Image prediction failed."}), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"status": "error",
                    "message": "Image size must not exceed 10MB."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=False)
