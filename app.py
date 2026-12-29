
from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError
import numpy as np
import os

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "petcare_v2_stage2_best.keras")

class_names = [
    "bacterial dermatosis",
    "demodicosis",
    "fungal infection",
    "healthy",
    "hypersensitivity dermatitis",
    "ringworm"
]

model = None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model": "PetCare V2 B0",
        "classes": class_names
    })


@app.route("/predict", methods=["POST"])
def predict():

    global model

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Please select an image"}), 400

    try:
        image = Image.open(file).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        if model is None:
            from tensorflow.keras.models import load_model
            model = load_model(MODEL_PATH)
            print("PetCare V2 B0 model loaded successfully!")

        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        all_predictions = {
            class_names[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(class_names))
        }

        if confidence < 60:
            status = "Low confidence - Veterinary review recommended"
        elif confidence < 80:
            status = "Moderate confidence - Veterinary confirmation recommended"
        else:
            status = "High model confidence - Veterinary confirmation still required"

        return jsonify({
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "status": status,
            "all_predictions": all_predictions,
            "disclaimer": "Preliminary AI screening only. Not a veterinary diagnosis."
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Invalid image file"}), 400

    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify({"error": "Prediction failed"}), 500


if __name__ == "__main__":
    app.run(debug=True)
