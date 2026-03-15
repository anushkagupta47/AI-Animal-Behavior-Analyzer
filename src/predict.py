import numpy as np
import cv2
from tensorflow.keras.models import load_model

model = load_model("model/animal_behavior_model.h5")

classes = ["aggressive", "fearful", "happy", "relaxed"]

def predict_behavior(image):

    img = cv2.resize(image, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    prediction = model.predict(img)
    label = classes[np.argmax(prediction)]

    return label