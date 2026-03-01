import streamlit as st
import pandas as pd
import numpy as np
import os
import tensorflow as tf
from PIL import Image
import plotly.express as px

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# --- Path Resolver for Local and HF Spaces ---
def resolve_model_path(model_name="best_model.keras"):
    """
    Flexible path resolver:
    1. Search in the same directory as the script (HF Space).
    2. Search in 'models/' folder at project root (Local).
    3. Search in 'models/' folder relative to current directory.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path_same_dir = os.path.join(script_dir, model_name)
    path_parent_models = os.path.join(os.path.dirname(script_dir), "models", model_name)
    path_relative_models = os.path.join("models", model_name)

    if os.path.exists(path_same_dir):
        return path_same_dir
    elif os.path.exists(path_parent_models):
        return path_parent_models
    elif os.path.exists(path_relative_models):
        return path_relative_models
    else:
        return os.path.join(MODEL_DIR, model_name)
    return None

# --- v4 Constants (EfficientNetB0 Standards) ---
IMG_SIZE = (224, 224)
CLASS_NAMES = [
    'Black-grass', 'Charlock', 'Cleavers', 'Common Chickweed', 'Common wheat', 
    'Fat Hen', 'Loose Silky-bent', 'Maize', 'Scentless Mayweed', 
    'Shepherds Purse', 'Small-flowered Cranesbill', 'Sugar beet'
]

def load_and_prep_image_v4(image_file):
    """
    Loads an image, resizes to 224x224.
    EfficientNetB0 handles rescaling internally.
    """
    img = Image.open(image_file)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0) 
    return img, img_array

def main():
    st.set_page_config(page_title="Plant Classifier v4 (EfficientNet)", layout="centered")


    # ── KagglePro: Competition Banner
    st.html(
        """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
        🏆 <a href="https://www.kaggle.com/competitions/plant-seedlings-classification" target="_blank" style="color:#4fc3f7;text-decoration:none;">Plant Seedlings Classification</a>
        &nbsp;|&nbsp; 📊 Multi-Class Classification (CV)
        &nbsp;|&nbsp; Metric: <b>MeanF1-Score</b>
        </div>"""
    )

    st.title("🌱 Plant Seedlings Classification v4")

    # ── KagglePro: About Expander

    with st.expander("ℹ️ About this Competition"):

        st.markdown(

            """

            **Competition:** [Plant Seedlings Classification](https://www.kaggle.com/competitions/plant-seedlings-classification)  \n

            **Type:** Multi-Class Classification (CV) &nbsp;|&nbsp; **Metric:** MeanF1-Score  \n


            Bitki fide görüntülerinden 12 tür arasında CNN transfer öğrenimi ile sınıflandırma yapıyoruz.


            > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*

            """

        )

    st.info("This application uses the **EfficientNetB0** model (v4) with fixed evaluation mapping.")
    
    # --- Load Model v4 ---
    model_path = resolve_model_path()
    if model_path:
        try:
            model = tf.keras.models.load_model(model_path)
            st.success(f"Model Loaded: {os.path.basename(model_path)}")
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return
    else:
        st.error("Model file (best_model.keras) not found!")
        st.info("Please run notebook v4 and save the model to the `models/` directory.")
        return

    st.markdown("---")

    tab1, tab2 = st.tabs(["Single Analysis", "Batch Prediction"])

    # --- Single Entry ---
    with tab1:
        st.header("Upload a Single Image")
        uploaded_file = st.file_uploader("Choose a seedling image...", type=["jpg", "png", "jpeg"])
        if uploaded_file is not None:
            original_img, processed_img = load_and_prep_image_v4(uploaded_file)
            st.image(original_img, caption='Uploaded Image', use_container_width=True)
            
            if st.button("Predict"):
                with st.spinner('EfficientNet is analyzing the image...'):
                    prediction = model.predict(processed_img)
                    predicted_class = CLASS_NAMES[np.argmax(prediction[0])]
                    confidence = 100 * np.max(prediction[0])
                    
                    st.write(f"### Prediction: **{predicted_class}**")
                    st.write(f"Confidence: **{confidence:.2f}%**")
                    
                    # Probability Distribution
                    scores_df = pd.DataFrame({'Species': CLASS_NAMES, 'Probability': prediction[0]})
                    fig = px.bar(scores_df, x='Probability', y='Species', orientation='h', 
                                 title="Probability Distribution", template="plotly_white")
                    st.plotly_chart(fig)

    # --- Batch Entry ---
    with tab2:
        st.header("Upload Multiple Images")
        uploaded_files = st.file_uploader("Upload seedling images...", type=["jpg", "png", "jpeg"], accept_multiple_files=True)
        if uploaded_files and st.button("Start Batch Prediction"):
            results = []
            progress = st.progress(0)
            
            for i, file in enumerate(uploaded_files):
                _, processed_img = load_and_prep_image_v4(file)
                pred = model.predict(processed_img, verbose=0)
                pred_label = CLASS_NAMES[np.argmax(pred)]
                results.append({'file': file.name, 'species': pred_label})
                progress.progress((i + 1) / len(uploaded_files))
                
            results_df = pd.DataFrame(results)
            st.write("### Prediction Results:")
            st.dataframe(results_df)
            
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download submission_v4.csv", csv, "submission_v4.csv", "text/csv")

if __name__ == "__main__":
    main()

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>19_PlantSeedlings_CV</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/plant-seedlings-classification' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: MeanF1-Score"
    "</div>",
    unsafe_allow_html=True,
)
