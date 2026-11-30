import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model once
model = tf.keras.models.load_model("LungDisease_model.keras")

# Class names
class_names = [
    "Normal",
    "Corona Virus Disease",
    "Tuberculosis"
]


def predict(img):  
    # Resize image
    img = img.resize((224, 224))

    # Convert to array
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Prediction
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)
    predicted_class = class_names[predicted_index]

    confidence = float(np.max(predictions) * 100)

    return f"Prediction: {predicted_class}\nConfidence: {confidence:.2f}%"


# Gradio Interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Chest X-ray"),
    outputs=gr.Textbox(label="Prediction"),
    title="Chest X-ray Disease Classification",
    description="Upload a chest X-ray image to classify it as Normal, Corona Virus Disease, or Tuberculosis."
)

demo.launch()