
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Brain Tumor MRI Classification",
    page_icon="🧠",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "custom_cnn_final.keras"

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# Header
st.title("🧠 Brain Tumor MRI Classification")
st.markdown(
    "### Deep Learning Based MRI Image Classification"
)
st.write(
    "Upload a brain MRI image to predict its category "
    "using a trained Custom CNN model."
)

# Sidebar
with st.sidebar:
    st.header("About the Project")
    st.write("**Model:** Custom CNN")
    st.write("**Image Size:** 224 × 224")
    st.write("**Classes:** 4")
    st.divider()
    st.info(
        "This application is developed for "
        "educational purposes only."
    )

# Upload
uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded MRI Image")
        st.image(
            image,
            caption="Your uploaded MRI scan",
            use_container_width=True
        )

    with col2:
        st.subheader("Prediction")

        if st.button("🔍 Predict Tumor Category", type="primary"):

            with st.spinner("Analyzing MRI image..."):

                model = load_model()

                resized_image = image.resize((224, 224))
                image_array = np.array(resized_image) / 255.0
                image_array = np.expand_dims(image_array, axis=0)

                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                predicted_index = int(np.argmax(predictions[0]))
                predicted_class = class_names[predicted_index]
                confidence = float(
                    predictions[0][predicted_index]
                ) * 100

            st.success("Prediction Completed!")
            st.subheader(predicted_class)
            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.write("### Class-wise Prediction Scores")

            for i, name in enumerate(class_names):
                score = float(predictions[0][i]) * 100
                st.write(f"**{name}:** {score:.2f}%")
                st.progress(float(predictions[0][i]))

st.divider()

st.caption(
    "Disclaimer: This is an educational machine learning project. "
    "It is not a medical diagnostic tool. Please consult a qualified "
    "medical professional for medical advice."
)
