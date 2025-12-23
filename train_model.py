import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Constants
ARTIFACTS_DIR = "artifacts"
DATA_FILE = "urban_building_stock_datasets.csv"
MODELS_FILE = os.path.join(ARTIFACTS_DIR, "models.pkl")
MLP_MODEL_FILE = os.path.join(ARTIFACTS_DIR, "mlp_model.keras")
METADATA_FILE = os.path.join(ARTIFACTS_DIR, "metadata.json")

def load_data():
    print(f"Loading data from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    df = df.drop_duplicates()
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Target
    target = 'Energy_Use_Intensity'
    
    # Leakage columns to drop
    leakage_cols = [
        'Energy_Use_Intensity',
        'Heating_Usage',
        'Total_Heating_Energy',
        'Total_Electricity_Energy',
        'Interior_Lighting_Energy',
        'Interior_Equipment_Energy',
        'Water_Systems_Energy'
    ]
    
    # Drop leakage columns if they exist
    cols_to_drop = [c for c in leakage_cols if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df[target]
    
    # Feature Engineering: Avg_Envelope_U
    # Ensure columns exist before calculating
    u_val_cols = [
        'Wall_Insulation_U-Value',
        'Roof_Insulation_U-Value',
        'Window_Insulation_U-Value',
        'Floor_Insulation_U-Value'
    ]
    if all(col in X.columns for col in u_val_cols):
        X['Avg_Envelope_U'] = X[u_val_cols].mean(axis=1)
    
    return X, y

def train_models():
    if not os.path.exists(ARTIFACTS_DIR):
        os.makedirs(ARTIFACTS_DIR)

    df = load_data()
    X, y = preprocess_data(df)
    
    # Save metadata for UI
    metadata = {
        "columns": list(X.columns),
        "dtypes": {col: str(X[col].dtype) for col in X.columns},
        "categorical_unique_values": {
            col: list(X[col].unique()) for col in X.select_dtypes(include=['object']).columns
        }
    }
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Identify column types
    cat_cols = X.select_dtypes(include=['object']).columns
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    
    # Preprocessing pipelines
    # 1. Pipeline for Tree-based models (RF): Just encode categoricals. Scaling not strictly necessary but good practice.
    # 2. Pipeline for Linear/NN models (ElasticNet, MLP): Encode categoricals + Scale numericals.
    
    # We will use a common preprocessor that does both encodings + scaling.
    # RF works fine with scaled data too.
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    
    # Split data fitting for preprocessor
    print("Fitting preprocessor...")
    X_train_processed = preprocessor.fit_transform(X_train)
    # X_test_processed = preprocessor.transform(X_test) # Not strictly needed for training/saving but for eval
    
    # --- Train Random Forest ---
    print("Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_processed, y_train)
    
    # --- Train Elastic Net ---
    print("Training Elastic Net...")
    en_model = ElasticNetCV(cv=5, random_state=42, n_jobs=-1)
    en_model.fit(X_train_processed, y_train)
    
    # --- Train Neural Network ---
    print("Training MLP Neural Network...")
    input_dim = X_train_processed.shape[1]
    mlp_model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    mlp_model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    mlp_model.fit(X_train_processed, y_train, epochs=5, batch_size=1024, verbose=1, validation_split=0.2)
    
    # Save artifacts
    print("Saving artifacts...")
    models_dict = {
        "preprocessor": preprocessor,
        "random_forest": rf_model,
        "elastic_net": en_model
    }
    joblib.dump(models_dict, MODELS_FILE)
    mlp_model.save(MLP_MODEL_FILE)
    
    print("Training complete!")

if __name__ == "__main__":
    train_models()
