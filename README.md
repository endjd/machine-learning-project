# Urban Building Energy Predictor

## Description
This application predicts the Energy Use Intensity of urban buildings using Machine Learning. It provides an interface to switch between Random Forest, Elastic Net, and Neural Network models.

## Setup & Installation

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

## Training
The application requires pre-trained model artifacts. On the first run, the app will detect missing artifacts and offer a button to train the models automatically. Alternatively, you can run the training script manually:
```bash
python train_model.py
```
This will generate the necessary files in the `artifacts/` directory.

## Models Used
- Random Forest Regressor
- Elastic Net
- MLP Neural Network (TensorFlow/Keras)
