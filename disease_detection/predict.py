import tensorflow as tf
import numpy as np
import json
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_PATH = RESULTS_DIR / "tomato_disease_cnn.keras"
CLASS_PATH = RESULTS_DIR / "class_names.json"

# Load trained model
print("Loading Tomato Disease Detection Model...")

model = tf.keras.models.load_model(MODEL_PATH)

# Load disease names
with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("Model loaded successfully!")

# Get image path
image_path = input("\nEnter the full path of a tomato leaf image: ").strip().strip('"')

# Load and process image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(128, 128)
)

image_array = tf.keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Make prediction
predictions = model.predict(image_array, verbose=0)

predicted_index = np.argmax(predictions[0])
predicted_disease = class_names[predicted_index]
confidence = predictions[0][predicted_index] * 100

# Display result
print("\n-------------------------------")
print(" TOMATO DISEASE DETECTION")
print("-------------------------------")
print("Predicted Disease:", predicted_disease)
print(f"Confidence: {confidence:.2f}%")
print("-------------------------------")