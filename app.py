import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model
import pandas as pd
import os

# Page settings
st.set_page_config(page_title="Animal Behavior Analyzer", layout="centered")

# Title
st.title("AI-Based Animal Behavior Analyzer")

# Description
st.markdown(
"""
This AI system analyzes animal images and predicts behavioral states 
such as **Happy, Relaxed, Aggressive, or Fearful** using a deep learning model (MobileNetV2).

Upload an image of an animal to see the predicted behavior and confidence levels.
"""
)

st.write("Upload an animal image to detect behavior.")

# Load trained model
model = load_model("model/animal_behavior_model.h5")

# Behavior classes
classes = ["aggressive", "fearful", "happy", "relaxed"]

# Upload image
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png", "jfif"]
)

# Run prediction if image uploaded
if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file)
    image = np.array(image)

    # Show image
    st.image(image, caption="Uploaded Animal Image", use_container_width=True)

    # Save uploaded image for future dataset
    save_folder = "dataset_new"

    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    image_path = os.path.join(save_folder, uploaded_file.name.split(".")[0] + ".jpg")

    cv2.imwrite(image_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    st.info("Image saved to dataset_new folder for future training.")

    st.divider()

    # Preprocess image
    img = cv2.resize(image, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    # Predict behavior
    prediction = model.predict(img)[0]

    result = classes[np.argmax(prediction)]

    # Show result
    st.success("Predicted Behavior: " + result)

    # Confidence scores
    st.subheader("Prediction Confidence")

    for i, prob in enumerate(prediction):
        st.write(f"{classes[i]} : {prob*100:.2f}%")

    # Create dataframe for visualization
    data = {
        "Behavior": classes,
        "Confidence": prediction
    }

    df = pd.DataFrame(data)

    # Bar chart
    st.bar_chart(df.set_index("Behavior"))

# Model information section
st.markdown("### Model Information")

st.write("""
- Model Architecture: **MobileNetV2 (Transfer Learning)**
- Input Size: **224 × 224 pixels**
- Classes: **Aggressive, Fearful, Happy, Relaxed**
- Framework: **TensorFlow / Keras**
""")