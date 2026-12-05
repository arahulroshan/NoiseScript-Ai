
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import io
import base64

from PIL import Image
from utils.image_processing import remove_noise

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# --------------------------------
# LOAD ALPHABET MODEL
# --------------------------------

alphabet_model = tf.keras.models.load_model(
    "models/alphabet_model.keras"
)

print("Alphabet Model Loaded Successfully!")

CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


# --------------------------------
# HOME
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# READ IMAGE
# --------------------------------

def read_image(file):
    return Image.open(
        io.BytesIO(file.read())
    ).convert("L")


# --------------------------------
# PREPROCESS ALPHABET IMAGE
# --------------------------------

def prepare_alphabet(image):

    image = image.convert("L")
    image_array = np.array(image)

    coords = np.argwhere(image_array > 30)

    if len(coords) == 0:
        raise ValueError("Please draw a character first.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = image_array[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    final_image = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    final_image[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    final_image = final_image.astype("float32") / 255.0

    # Match training orientation
    final_image = np.transpose(final_image)

    return final_image.reshape(1, 28, 28, 1)


# --------------------------------
# ALPHABET RECOGNITION
# --------------------------------

@app.route("/recognize/alphabet", methods=["POST"])
def recognize_alphabet():

    try:
        file = request.files.get("image")

        if file is None:
            return jsonify({
                "error": "No image uploaded"
            }), 400

        image = read_image(file)
        image_array = prepare_alphabet(image)

        prediction = alphabet_model.predict(
            image_array,
            verbose=0
        )

        # TOP 5 PREDICTIONS
        top_indices = np.argsort(
            prediction[0]
        )[-5:][::-1]

        top_predictions = []

        for i in top_indices:
            top_predictions.append({
                "character": CHARACTERS[int(i)],
                "confidence": round(
                    float(prediction[0][i] * 100), 2
                )
            })

        index = int(top_indices[0])

        character = CHARACTERS[index]
        confidence = float(prediction[0][index] * 100)

        return jsonify({
            "character": character,
            "confidence": round(confidence, 2),
            "top_predictions": top_predictions,
            "message": "Alphabet recognition completed"
        })

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 400


# --------------------------------
# GENERAL RECOGNITION ROUTE
# --------------------------------

@app.route("/recognize/<mode>", methods=["POST"])
def recognize(mode):

    if mode == "alphabet":
        return recognize_alphabet()

    if mode in ["digit", "word", "sentence"]:
        return jsonify({
            "error": f"{mode.capitalize()} recognition is not connected yet."
        }), 501

    return jsonify({
        "error": "Invalid recognition mode"
    }), 400


# --------------------------------
# DIGIT ROUTE
# --------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    return jsonify({
        "error": "Digit model is not trained and connected yet."
    }), 501


# --------------------------------
# NOISE REMOVAL
# --------------------------------

@app.route("/remove-noise", methods=["POST"])
def noise_removal():

    try:
        file = request.files.get("image")

        if file is None:
            return jsonify({
                "error": "No image uploaded"
            }), 400

        image = read_image(file)

        cleaned = remove_noise(np.array(image))

        success, encoded = cv2.imencode(
            ".png", cleaned
        )

        if not success:
            raise ValueError("Unable to encode cleaned image")

        image_base64 = base64.b64encode(
            encoded.tobytes()
        ).decode("utf-8")

        return jsonify({
            "image": image_base64,
            "message": "Noise removal completed"
        })

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 400


# --------------------------------
# ERROR HANDLER
# --------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Image exceeds the 10 MB upload limit."
    }), 413


# --------------------------------
# RUN APPLICATION
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)
