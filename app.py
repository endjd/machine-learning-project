import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

# Constants
ARTIFACTS_DIR = "artifacts"
MODELS_FILE = os.path.join(ARTIFACTS_DIR, "models.pkl")
MLP_MODEL_FILE = os.path.join(ARTIFACTS_DIR, "mlp_model.keras")
METADATA_FILE = os.path.join(ARTIFACTS_DIR, "metadata.json")

# Page Config
st.set_page_config(page_title="Urban Building Energy Predictor", layout="wide")

@st.cache_resource
def load_models():
    """Load preprocessors and models."""
    if not os.path.exists(MODELS_FILE) or not os.path.exists(MLP_MODEL_FILE):
        return None, None
        
    models_dict = joblib.load(MODELS_FILE)
    mlp_model = load_model(MLP_MODEL_FILE)
    return models_dict, mlp_model

def load_metadata():
    if not os.path.exists(METADATA_FILE):
        return None
    with open(METADATA_FILE, "r") as f:
        return json.load(f)

def run_training():
    """Run training script."""
    with st.spinner("Training models... This might take a minute."):
        # Import here to avoid running on module load
        import train_model
        train_model.train_models()
    st.success("Training complete! Please reload the page.")

def main():
    st.title("🏙️ Urban Building Energy Predictor")
    
    # Check for artifacts
    if not os.path.exists(ARTIFACTS_DIR) or not os.listdir(ARTIFACTS_DIR):
        st.warning("Model artifacts not found. Please train the model first.")
        if st.button("Train Models"):
            run_training()
        return

    # Load models
    models_dict, mlp_model = load_models()
    metadata = load_metadata()
    
    if models_dict is None or metadata is None:
        st.error("Error loading models/metadata. Please re-train.")
        if st.button("Re-train Models"):
            run_training()
        return

    preprocessor = models_dict["preprocessor"]
    rf_model = models_dict["random_forest"]
    en_model = models_dict["elastic_net"]

    # Sidebar - Model Selection
    st.sidebar.header("Configuration")
    model_choice = st.sidebar.selectbox(
        "Select Model",
        ["Random Forest", "Elastic Net", "Neural Network (MLP)"]
    )
    
    st.subheader("Input Building Parameters")
    
    # Generate Inputs dynamically
    inputs = {}
    cols = metadata["columns"]
    dtypes = metadata["dtypes"]
    cat_values = metadata["categorical_unique_values"]
    
    # We want to organize inputs reasonably. For now, 3 columns.
    c1, c2, c3 = st.columns(3)
    col_objects = [c1, c2, c3]
    
    # Exclude engineered feature from input if it was based on raw features we input
    # 'Avg_Envelope_U' is calculated from 4 other U-values. We should ask for raw values and calc it manually.
    exclude_inputs = ['Avg_Envelope_U'] 
    
    for i, col_name in enumerate(cols):
        if col_name in exclude_inputs:
            continue
            
        col_obj = col_objects[i % 3]
        
        if col_name in cat_values:
            options = cat_values[col_name]
            inputs[col_name] = col_obj.selectbox(col_name, options)
        else:
            # Numeric inputs
            # Try to infer step/format from data if possible, else default
            inputs[col_name] = col_obj.number_input(col_name, value=0.0)

    # Prediction Logic
    if st.button("Predict Energy Use Intensity"):
        # Create DF
        input_df = pd.DataFrame([inputs])
        
        # Feature Engineering (Replicate logic from train_model.py)
        # Avg_Envelope_U
        u_val_cols = [
            'Wall_Insulation_U-Value',
            'Roof_Insulation_U-Value',
            'Window_Insulation_U-Value',
            'Floor_Insulation_U-Value'
        ]
        if all(col in input_df.columns for col in u_val_cols):
            input_df['Avg_Envelope_U'] = input_df[u_val_cols].mean(axis=1)
        
        # Preprocess
        try:
            X_processed = preprocessor.transform(input_df)
            
            # Predict
            prediction = 0
            if model_choice == "Random Forest":
                prediction = rf_model.predict(X_processed)[0]
            elif model_choice == "Elastic Net":
                prediction = en_model.predict(X_processed)[0]
            elif model_choice == "Neural Network (MLP)":
                prediction = mlp_model.predict(X_processed, verbose=0)[0][0]
            
            st.success(f"**Predicted Energy Use Intensity:** {prediction:,.2f}")
            
        except Exception as e:
            st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
