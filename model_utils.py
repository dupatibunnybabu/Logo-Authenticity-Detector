from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

IMG_HEIGHT = 224
IMG_WIDTH = 224
MODEL_PATH = Path("models/vgg_logo_model.keras")

def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python train.py' first."
        )
    return tf.keras.models.load_model(MODEL_PATH)

def prepare_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Please upload a valid image.")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    image = np.asarray(image, dtype=np.float32)
    image = np.expand_dims(image, axis=0)
    return preprocess_input(image)

def predict_logo(model, image_path):
    """
    Training label convention:
      fake = 0
      genuine = 1

    A sigmoid output >= 0.5 means Genuine.
    """
    batch = prepare_image(image_path)
    probability_genuine = float(model.predict(batch, verbose=0)[0][0])
    if probability_genuine >= 0.5:
        return "Genuine", probability_genuine
    return "Fake", 1.0 - probability_genuine
