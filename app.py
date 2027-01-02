
from flask import Flask, render_template, request
from pathlib import Path
from werkzeug.utils import secure_filename

import tensorflow as tf
import numpy as np
from PIL import Image
import uuid

from src.data_loader import DISEASES, IMG_SIZE

# --------------------------------------------------
# 1. Flask configuration
# --------------------------------------------------

app = Flask(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = PROJECT_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# --------------------------------------------------
# 2. Model paths
# --------------------------------------------------

MODEL_PATHS = {
    "CNN": PROJECT_DIR / "models" / "best_cnn.keras",
    "DenseNet121": PROJECT_DIR / "models" / "best_densenet.keras"
}

# --------------------------------------------------
# 3. Load both trained models
# --------------------------------------------------

print("Loading trained models...")

models = {}

for model_name, model_path in MODEL_PATHS.items():

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    models[model_name] = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    print(f"{model_name} loaded successfully!")

print("Both models are ready.")

# --------------------------------------------------
# 4. Check uploaded file extension
# --------------------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# 5. Preprocess uploaded X-ray
# --------------------------------------------------

def preprocess_xray(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Same preprocessing used during model training
    image_array = tf.keras.applications.densenet.preprocess_input(
        image_array
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# 6. Predict diseases
# --------------------------------------------------

def predict_diseases(image_path, model_name):

    model = models[model_name]

    image_array = preprocess_xray(image_path)

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    results = []

    for disease, score in zip(DISEASES, predictions):

        results.append({
            "disease": disease,
            "score": round(float(score) * 100, 2)
        })

    # Sort by highest prediction score
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results


# --------------------------------------------------
# 7. Home page
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------------------------
# 8. Upload and prediction route
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "xray" not in request.files:
        return "No X-ray image uploaded.", 400

    file = request.files["xray"]

    model_name = request.form.get("model")

    if file.filename == "":
        return "Please select an X-ray image.", 400

    if model_name not in models:
        return "Invalid model selected.", 400

    if not allowed_file(file.filename):
        return "Only PNG, JPG and JPEG images are allowed.", 400

    try:

        filename = secure_filename(file.filename)

        unique_filename = (
            str(uuid.uuid4()) + "_" + filename
        )

        image_path = (
            UPLOAD_FOLDER / unique_filename
        )

        file.save(str(image_path))

        # Verify that the uploaded file is a valid image
        with Image.open(image_path) as image:
            image.verify()

        # Generate predictions
        results = predict_diseases(
            image_path,
            model_name
        )

        return render_template(
            "index.html",
            results=results,
            model_name=model_name,
            image_file=unique_filename
        )

    except Exception as error:

        print("Prediction error:", error)

        return "Unable to process this image. Please upload a valid X-ray image.", 400


# --------------------------------------------------
# 9. File size error
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return "Image is too large. Maximum size is 10 MB.", 413


# --------------------------------------------------
# 10. Run Flask application
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
