from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import base64
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load numerical Random Forest model
model = joblib.load("PCOS_Best_Model.pkl")
features = joblib.load("PCOS_Features.pkl")

# Load ultrasound image models
image_rf_model = joblib.load("PCOS_Image_RF.pkl")
image_cnn_model = load_model("PCOS_Image_CNN.keras")


# Home page
@app.route("/")
def home():
    return render_template("index.html", features=features)


# Numerical PCOS prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = {
            feature: float(request.form[feature])
            for feature in features
        }

        data = pd.DataFrame([values], columns=features)

        prediction = int(model.predict(data)[0])
        probability = float(model.predict_proba(data)[0][1]) * 100

        if prediction == 1:
            result = "PCOS Detected"
            guidelines = [
                "Consult a gynecologist for confirmation.",
                "Follow a balanced and nutritious diet.",
                "Exercise regularly.",
                "Maintain healthy sleep habits.",
                "Discuss symptoms and appropriate tests with your doctor.",
                "Take medicines only if prescribed by a doctor."
            ]
        else:
            result = "No PCOS Detected"
            guidelines = [
                "Continue a healthy diet and regular exercise.",
                "Maintain a regular sleep schedule.",
                "Monitor menstrual cycle regularity.",
                "Attend routine health checkups.",
                "Consult a doctor if PCOS-related symptoms occur."
            ]

        return render_template(
            "index.html",
            features=features,
            result=result,
            probability=round(probability, 2),
            guidelines=guidelines
        )

    except (ValueError, KeyError) as e:
        return render_template(
            "index.html",
            features=features,
            error=str(e)
        )


# Ultrasound image prediction
@app.route("/predict_image", methods=["POST"])
def predict_image():
    try:
        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:
            raise ValueError("Please select an ultrasound image.")

        # Read uploaded image
        image_bytes = uploaded_file.read()

        if not image_bytes:
            raise ValueError("The uploaded image is empty.")

        if len(image_bytes) > 10 * 1024 * 1024:
            raise ValueError("Image must be smaller than 10 MB.")

        # Validate and prepare image for display
        from io import BytesIO

        original_image = Image.open(BytesIO(image_bytes))
        original_image.load()

        if original_image.format not in ("JPEG", "PNG"):
            raise ValueError("Please upload a JPG or PNG image.")

        image_mime = (
            "image/png"
            if original_image.format == "PNG"
            else "image/jpeg"
        )

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        uploaded_image = (
            f"data:{image_mime};base64,{image_base64}"
        )

        # Preprocess image exactly as during training
        img = original_image.convert("L")
        img = img.resize((128, 128))

        img_array = np.array(
            img, dtype=np.float32
        ) / 255.0

        # Random Forest image prediction
        rf_input = img_array.reshape(1, -1)

        rf_prediction = int(
            image_rf_model.predict(rf_input)[0]
        )

        rf_probs = image_rf_model.predict_proba(rf_input)[0]

        rf_index = list(
            image_rf_model.classes_
        ).index(rf_prediction)

        rf_confidence = float(
            rf_probs[rf_index]
        ) * 100

        # CNN image prediction
        cnn_input = img_array.reshape(
            1, 128, 128, 1
        )

        cnn_probability = float(
            image_cnn_model.predict(
                cnn_input, verbose=0
            )[0][0]
        )

        cnn_prediction = int(
            cnn_probability >= 0.5
        )

        if cnn_prediction == 1:
            cnn_confidence = cnn_probability * 100
        else:
            cnn_confidence = (1 - cnn_probability) * 100

        # Class labels
        class_names = ["Normal", "PCO"]

        rf_result = class_names[rf_prediction]
        cnn_result = class_names[cnn_prediction]

        # Health recommendations based on CNN result
        if cnn_prediction == 1:
            image_guidelines = [
                "Consult a gynecologist to review the ultrasound findings.",
                "Discuss menstrual symptoms and recommended hormone tests.",
                "Maintain balanced nutrition and regular physical activity.",
                "Do not start medication without medical advice."
            ]
        else:
            image_guidelines = [
                "Continue healthy lifestyle habits.",
                "Monitor menstrual symptoms if present.",
                "Consult a doctor if symptoms persist, even with a normal-looking ultrasound."
            ]

        # Display image and both predictions
        return render_template(
            "index.html",
            features=features,
            uploaded_image=uploaded_image,
            rf_image_result=rf_result,
            rf_image_confidence=round(rf_confidence, 2),
            cnn_image_result=cnn_result,
            cnn_image_confidence=round(cnn_confidence, 2),
            image_guidelines=image_guidelines
        )

    except (
        ValueError,
        UnidentifiedImageError,
        OSError
    ) as e:
        return render_template(
            "index.html",
            features=features,
            image_error=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True, port=5001)