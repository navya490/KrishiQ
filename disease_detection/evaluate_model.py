import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset" / "tomato_split" / "validation"
MODEL_PATH = PROJECT_DIR / "results" / "tomato_disease_cnn_balanced.keras"
CLASS_PATH = PROJECT_DIR / "results" / "class_names.json"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

print("Loading trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("Loading validation dataset...")

validation_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

true_labels = np.concatenate([
    labels.numpy() for images, labels in validation_data
])

validation_images = validation_data.map(
    lambda images, labels: images
)

print("\nGenerating predictions...")

predictions = model.predict(validation_images)

predicted_labels = np.argmax(predictions, axis=1)

print("\nCNN MODEL EVALUATION")
print("----------------------------")

accuracy = accuracy_score(true_labels, predicted_labels)

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("----------------------------")

print(classification_report(
    true_labels,
    predicted_labels,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("----------------------------")

print(confusion_matrix(
    true_labels,
    predicted_labels,
    labels=range(len(class_names))
))

print("\nEvaluation completed successfully!")