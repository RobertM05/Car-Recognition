import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import os

ELITE_CLASSES = [
    'Acura', 'Aston Martin', 'Audi', 'Bentley', 'Buick', 'Cadillac', 
    'Chrysler', 'Dodge', 'FIAT', 'GMC', 'INFINITI', 'Jeep', 'Land Rover', 
    'Lexus', 'Lincoln', 'MINI', 'Mazda', 'Mitsubishi', 'Porsche', 'Ram', 
    'Subaru', 'Volkswagen', 'Volvo'
]

MODELS = {
    "23 Brands (High Accuracy)": {
        "path": "car_classifier_23brands_efficientnet_b3 (3).keras",
        "size": (300, 300),
        "classes": ELITE_CLASSES,
        "use_tta": True
    },
    "33 Brands (Moderate Accuracy)": {
        "path": "car_classifier_33brands_efficientnet_b3 (2).keras",
        "size": (300, 300),
        "classes": [
            'Acura', 'Aston Martin', 'Audi', 'BMW', 'Bentley', 'Buick', 'Cadillac', 'Chevrolet', 
            'Chrysler', 'Dodge', 'FIAT', 'Ford', 'GMC', 'Honda', 'Hyundai', 'INFINITI', 
            'Jaguar', 'Jeep', 'Kia', 'Land Rover', 'Lexus', 'Lincoln', 'MINI', 'Mazda', 
            'Mercedes-Benz', 'Mitsubishi', 'Nissan', 'Porsche', 'Ram', 'Subaru', 'Toyota', 
            'Volkswagen', 'Volvo'
        ],
        "use_tta": True
    },
    "5 Brands (Highest Accuracy - Prototype)": {
        "path": "car_classifier_5brands_PRO(6).keras",
        "size": (224, 224),
        "classes": ['Aston Martin', 'Audi', 'MINI', 'Porsche', 'Ram'],
        "use_tta": False
    }
}

st.set_page_config(page_title="Car Recognition", layout="wide")

st.title("Car Brand Classifier")
st.sidebar.header("Settings")

model_choice = st.sidebar.selectbox("Choose Model", list(MODELS.keys()))
config = MODELS[model_choice]

st.sidebar.markdown("---")
with st.sidebar.expander("Supported Brands", expanded=False):
    st.write(f"**{len(config['classes'])} Brands Supported:**")
    st.write(", ".join(config['classes']))

@st.cache_resource(show_spinner=False)
def load_model(path):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)

with st.spinner(f"Loading {model_choice}..."):
    model = load_model(config["path"])

if model is None:
    st.error(f"Model not found: {config['path']}")
    st.info("Please ensure the model file is in the same directory as this script.")
    st.stop()
else:
    st.sidebar.success(f"Loaded: {config['path']}")

def predict_single(model, img_array):
    return model.predict(img_array, verbose=0)[0]

def process_and_predict(image_data, model, img_size, class_names, use_tta=False):
    img = Image.open(image_data)
    
    img_colored = img.convert('RGB')
    
    img_resized = ImageOps.fit(img_colored, img_size, method=Image.LANCZOS)
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    
    batch_standard = tf.expand_dims(img_array, 0)
    pred_final = predict_single(model, batch_standard)
    
    if use_tta:
        img_flipped = tf.image.flip_left_right(img_array)
        batch_flipped = tf.expand_dims(img_flipped, 0)
        pred_flipped = predict_single(model, batch_flipped)
        
        pred_final = (pred_final + pred_flipped) / 2.0

    top_class_idx = np.argmax(pred_final)
    top_class = class_names[top_class_idx]
    top_confidence = 100 * np.max(pred_final)

    return img_resized, top_class, top_confidence, pred_final

st.write(f"### Mode: **{model_choice}**")
st.write(f"Upload an image to classify it into one of the **{len(config['classes'])} supported brands**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg", "webp"])

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1])

    processed_img, label, conf, full_scores = process_and_predict(
        uploaded_file, 
        model, 
        config["size"], 
        config["classes"], 
        use_tta=config["use_tta"]
    )

    with col1:
        st.image(processed_img, caption=f"Input ({config['size'][0]}x{config['size'][1]})", use_container_width=True)

    with col2:
        st.subheader("Prediction Results")
        
        if conf > 85:
            st.success(f"**{label}**")
        elif conf > 60:
            st.warning(f"**{label}**")
        else:
            st.error(f"**{label}** (Low Confidence)")
            
        st.metric("Confidence Score", f"{conf:.2f}%")
        
        st.write("---")
        st.caption("Top 5 Probabilities:")
        
        top_5_indices = np.argsort(full_scores)[-5:][::-1]
        for idx in top_5_indices:
            class_name = config["classes"][idx]
            prob = full_scores[idx] * 100
            st.progress(int(prob), text=f"{class_name}: {prob:.1f}%")