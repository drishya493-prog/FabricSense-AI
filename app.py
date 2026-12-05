
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Page settings
st.set_page_config(
    page_title="FabricSense AI",
    page_icon="🧵",
    layout="centered"
)

# Load AI model
@st.cache_resource
def load_fabric_model():
    model = tf.keras.models.load_model(
        "FabricSense_AI.keras",
        compile=False
    )

    with open("class_names.json", "r") as file:
        class_names = json.load(file)

    return model, class_names

# App heading
st.title("🧵 FabricSense AI")
st.subheader("AI-Based Fabric Image Classification")

st.write(
    "Upload a fabric image and let the AI model predict "
    "its most likely fabric category."
)

# Load model
try:
    model, class_names = load_fabric_model()
    st.success("FabricSense AI model is ready!")
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

# Image upload
uploaded_file = st.file_uploader(
    "Upload a fabric image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fabric Image",
        use_container_width=True
    )

    if st.button("Analyse Fabric", type="primary"):
        with st.spinner("Analysing fabric image..."):

            # Prepare image
            image = image.resize((224, 224))
            image_array = np.array(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            # Apply MobileNetV2 preprocessing
            image_array = preprocess_input(image_array)

            # Predict
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # Get top 3 predictions
            top_indices = np.argsort(predictions)[::-1][:3]

            st.subheader("AI Prediction")

            predicted_index = top_indices[0]
            st.success(
                f"Predicted Fabric: {class_names[predicted_index]}"
            )

            st.subheader("Top 3 Model Scores")

            for index in top_indices:
                score = float(predictions[index]) * 100

                st.write(
                    f"**{class_names[index]} — {score:.2f}%**"
                )
                st.progress(min(score / 100, 1.0))

            st.caption(
                "These scores represent the model's output, "
                "not guaranteed confidence or verified fibre composition."
            )

st.divider()

st.caption(
    "FabricSense AI | Visual fabric category classification "
    "using MobileNetV2"
)
