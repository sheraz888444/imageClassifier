import cv2
import numpy as np
import streamlit as st
from keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image


def load_model():
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def classify_image(model, image):
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions, top=3)[0]
        
        return decoded_predictions
    except Exception as e:
        st.error(f"Error classifying image: {str(e)}")
        return None
    
def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼️", layout="centered")

    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()
    
    st.sidebar.title("AI Image Classifier")
    st.sidebar.write("Upload an image and let the AI tell you what it thinks is in it!")
    
    uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "png"])
    
    if uploaded_file is not None:
        # Create columns for layout
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        with col2:
            with st.spinner("Analyzing Image..."):
                pil_image = Image.open(uploaded_file)
                predictions = classify_image(model, pil_image)
                st.subheader("Predictions")
                if predictions:
                    for _, label, score in predictions:
                        st.write(f"**{label}**: {score:.2%}")
                        
                        
if __name__ == "__main__":
    main()