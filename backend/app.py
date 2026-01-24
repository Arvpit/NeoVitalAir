from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import uuid

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

# Load TRAINED model
model = tf.keras.models.load_model("../model/pneumonia_model.keras")

UPLOAD_FOLDER = "../uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_xray(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224,224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]
    return prediction


# ---------------- ROUTES ---------------- #

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    message = None

    if request.method == "POST":

        # 1️ No file key
        if "file" not in request.files:
            message = "Please upload a chest X-ray image."
            return render_template("predict.html", result=result, message=message)

        file = request.files["file"]

        # 2️ No file selected
        if file.filename == "":
            message = "No file selected. Please upload an image."
            return render_template("predict.html", result=result, message=message)

        # 3️ Invalid extension
        if not allowed_file(file.filename):
            message = "Invalid file format. Please upload JPG or PNG chest X-ray images only."
            return render_template("predict.html", result=result, message=message)

        # Save file
        filename = f"{uuid.uuid4()}_{file.filename}"
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        # 4️  Validate image content
        try:
            Image.open(path)
        except:
            message = "Invalid image file. This image cannot be processed."
            return render_template("predict.html", result=result, message=message)

        # 5️ CNN prediction (probability)
        prob = predict_xray(path)

        #  Heuristic X-ray validation
        if 0.45 <= prob <= 0.55:
            message = "This image does not appear to be a valid chest X-ray. Please upload a proper X-ray image."
            return render_template("predict.html", result=None, message=message)

        # 6️ Final classification
        result = "PNEUMONIA" if prob > 0.5 else "NORMAL"

    return render_template("predict.html", result=result, message=message)



if __name__ == "__main__":
    app.run(debug=True)
