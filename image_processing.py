
import cv2
import numpy as np
from PIL import Image


def remove_noise(image):

    if isinstance(image, Image.Image):
        image = np.array(image.convert("L"))

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    denoised = cv2.medianBlur(image, 3)

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(denoised)

    return enhanced


def preprocess_handwriting(image):

    cleaned = remove_noise(image)

    processed = cv2.adaptiveThreshold(
        cleaned,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return processed


def get_image_quality(image):

    if len(image.shape) == 3:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    score = cv2.Laplacian(
        image,
        cv2.CV_64F
    ).var()

    return round(float(score), 2)
