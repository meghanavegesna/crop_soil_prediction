import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
from PIL import Image

# ---------------------------
# Load trained models
# ---------------------------
cnn_model = load_model("soil_cnn_model.h5")   # CNN model for soil classification
ml_model = joblib.load("crop_recommendation_model (1).pkl")  # ML model for crop recommendation
scaler = joblib.load("scaler (1).pkl")            # Scaler for nutrients
le = joblib.load("label_encoder (1).pkl")         # Label encoder for crop names

# ---------------------------
# Soil → Nutrient Mapping (real values can be added here)
# ---------------------------
soil_to_nutrients = {
    "Black Soil": [70, 35, 38, 24, 58, 6.2, 190],
    "Cinder Soil": [85, 45, 48, 28, 62, 7.5, 210],
    "Laterite Soil": [55, 30, 35, 20, 50, 5.8, 170],
    "Peat Soil": [65, 50, 55, 21, 70, 5.5, 230],
    "Yellow Soil": [75, 40, 42, 25, 55, 6.0, 185],
    "sandy": [90, 40, 40, 26, 52, 6.5, 200],
    "clay": [60, 55, 44, 22, 60, 7.0, 180],
    "loamy": [80, 50, 50, 25, 65, 6.8, 220]
}

# ---------------------------
# Functions
# ---------------------------
def predict_soil(img_path):
    img = load_img(img_path, target_size=(128,128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = cnn_model.predict(img_array)
    # Map class index to soil type
    class_labels = list(soil_to_nutrients.keys())  # must match training order
    return class_labels[np.argmax(prediction)]

def recommend_crop(soil_type):
    if soil_type in soil_to_nutrients:
        nutrients = np.array(soil_to_nutrients[soil_type]).reshape(1,-1)
        nutrients_scaled = scaler.transform(nutrients)
        crop_pred = ml_model.predict(nutrients_scaled)
        return le.inverse_transform(crop_pred)[0]
    else:
        return "Nutrient data not available for this soil type."

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Soil & Crop Recommendation", layout="centered")
st.title("🌱 Soil & Crop Recommendation System")

uploaded_file = st.file_uploader("Upload a soil image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Soil Image", use_container_width=True)

    # Save temp file
    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Predict soil type
    soil_type = predict_soil("temp.jpg")
    st.success(f"🧾 Predicted Soil Type: **{soil_type}**")

    # Recommend crop
    crop = recommend_crop(soil_type)
    st.info(f"🌾 Recommended Crop: **{crop}**")
