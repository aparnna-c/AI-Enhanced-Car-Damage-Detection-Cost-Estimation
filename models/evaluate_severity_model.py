import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from sklearn.metrics import accuracy_score, classification_report
from PIL import Image

# -------------------------
# Paths
# -------------------------
model_path = "../models/severity_classifier.keras"  # adjust if needed
dataset_path = "../dataset/Damage Severity.v6i.multiclass/train"  # folder with all images

# -------------------------
# Load model
# -------------------------
model = load_model(model_path)
print("Model loaded successfully.")

# -------------------------
# Define classes
# -------------------------
# Adjust based on your model training
classes = ["minor", "moderate", "severe"]

# -------------------------
# Load images
# -------------------------
image_files = sorted([
    f for f in os.listdir(dataset_path) 
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

y_true = []
y_pred = []

for img_file in image_files:
    img_path = os.path.join(dataset_path, img_file)
    
    # Infer true label from filename if available (example: 0001_minor.jpg)
    label_found = False
    for i, cls in enumerate(classes):
        if cls in img_file.lower():
            y_true.append(i)
            label_found = True
            break
    if not label_found:
        print(f"Skipping {img_file}: no class label found in filename.")
        continue

    # Load image
    try:
        img = image.load_img(img_path, target_size=(224, 224))  # adjust target size
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # model expects batch dimension
        img_array /= 255.0  # normalize if your model was trained this way

        # Predict
        preds = model.predict(img_array)
        pred_class = np.argmax(preds, axis=1)[0]
        y_pred.append(pred_class)
    except Exception as e:
        print(f"Skipping {img_file}: {e}")
        continue

# -------------------------
# Metrics
# -------------------------
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=classes))

accuracy = accuracy_score(y_true, y_pred)
print(f"Overall Accuracy: {accuracy:.4f}")

