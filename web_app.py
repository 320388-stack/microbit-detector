import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import time
st.title("Microbit Component Detector")
st.write("Get ready, make sure component is face up")
model = load_model("keras_model.h5", compile=False)
st.write("model loaded")
f = open("labels.txt")
class_names = f.readlines()
#cleaning up
clean_names = []
for line in class_names:
    clean_names.append(line.strip().split(" ", 1)[1])
st.write(clean_names)
drawers = {"Air Quality (EQI) Board": "PRO-001", "Environmental Control Board": "PRO-002", "Blank": "Nothing detected, make sure component is face up", "Motor Driver Board": "PRO-003", "All In One Robotics Board": "PRO-004", "Servo Control Board": "PRO-005", "Arcade Controller": "PRO-006", "Game Controller": "PRO-007"}
image = st.file_uploader("Take a photo of the component", type=["jpg", "jpeg", "png"])
if image is not None:
    img = Image.open(image)
    img = img.convert("RGB")
    img_array = np.array(img)
    st.write("capturing!")
    working = cv2.resize(img_array, (224, 224))
    st.write(working.shape)
    corrected_fixed = working / 127.5 - 1
    st.write(corrected_fixed.shape)
    data = np.expand_dims(corrected_fixed, axis=0)
    st.write(data.shape)
    scores = model.predict(data)[0]
    winner = np.argmax(scores)
    st.write(drawers[clean_names[winner]])

