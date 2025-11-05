import os
import logging
import json
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- 1. CONFIGURATION AND SETUP ---

# Configure logging for clear console output
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Define the path for the saved model
MODEL_PATH = 'fabric_classifier.joblib'

# Define input features (parameters that affect fabric quality)
FEATURE_COLS = [
    'Machine_Setting_RPM',
    'Temperature_C',
    'Humidity_Percent',
    'Machine_Age_Years',
    'Material_Density'
]

# --- 2. MODEL TRAINING AND SAVING ---

def train_and_save_model():
    """
    Simulates training a classification model to predict fabric quality grade (A, B, C)
    based on production parameters.
    """
    # Check if the model already exists to avoid re-training every time the server restarts
    if os.path.exists(MODEL_PATH):
        logging.info("Model already exists. Skipping training.")
        return

    logging.info("Starting model training simulation...")

    # Create synthetic dataset based on common manufacturing factors
    np.random.seed(42)
    N_SAMPLES = 1000
    data = {
        'Machine_Setting_RPM': np.random.randint(600, 1200, N_SAMPLES),
        'Temperature_C': np.random.uniform(25.0, 35.0, N_SAMPLES),
        'Humidity_Percent': np.random.uniform(60, 95, N_SAMPLES),
        'Machine_Age_Years': np.random.randint(1, 5, N_SAMPLES),
        'Material_Density': np.random.uniform(0.8, 1.2, N_SAMPLES)
    }
    df = pd.DataFrame(data)

    # Simple rule-based labeling for demonstration:
    # High RPM and high humidity (common causes of defect) lead to Grade C.
    def get_grade(row):
        score = 0
        if row['Machine_Setting_RPM'] > 1000 or row['Humidity_Percent'] > 90:
            score += 2
        elif row['Temperature_C'] > 32:
            score += 1
        if row['Material_Density'] < 0.85 or row['Material_Density'] > 1.15:
            score += 1

        if score >= 3:
            return 'C' # High Defect - CRITICAL
        elif score == 0:
            return 'A' # Excellent Quality - LOW
        else:
            return 'B' # Acceptable Quality - MEDIUM

    df['Quality_Grade'] = df.apply(get_grade, axis=1)

    X = df[FEATURE_COLS]
    y = df['Quality_Grade']

    # Train a RandomForest Classifier (Robust choice for quick demos)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)

    # Save the model using joblib
    dump(model, MODEL_PATH)
    logging.info(f"Model trained and saved successfully as {MODEL_PATH}")

# --- 3. MODEL DEPLOYMENT (FLASK API) ---

# Initialize the model variable
CLASSIFIER_MODEL = None
try:
    # Load the trained model when the API starts
    CLASSIFIER_MODEL = load(MODEL_PATH)
    logging.info("Model loaded into API memory.")
except FileNotFoundError:
    # This error occurs if the server is run before training_and_save_model()
    logging.error(f"Model file {MODEL_PATH} not found. Ensure training runs successfully.")
except Exception as e:
    logging.error(f"Error loading model: {e}")

# Initialize Flask App
app = Flask(__name__)
# Enable CORS so the HTML dashboard can communicate with the API
CORS(app)

# --- 4. INTEGRATION SIMULATION ---

def log_to_factory_system(prediction_data):
    """
    Simulates logging the final quality prediction and production data
    back into a centralized factory database or QMS system.
    """
    # In a real system, this is where you'd connect to a database or external API.
    logging.info("--- FACTORY SYSTEM LOG ---")
    logging.info(f"Logged Final Production Result: {json.dumps(prediction_data)}")
    logging.info("--------------------------")

# --- 5. API ENDPOINT ---

@app.route('/api/grade_fabric', methods=['POST'])
def grade_fabric():
    """
    API endpoint that accepts production parameters, runs the prediction,
    and returns the Quality Grade (A, B, or C) and a recommended action.
    """
    if CLASSIFIER_MODEL is None:
        return jsonify({"error": "Model not loaded. Server is not ready."}), 503

    try:
        data = request.get_json(force=True)
        logging.info(f"Received data for grading: {data}")

        # Ensure all required features are present
        input_data_for_model = [data.get(col) for col in FEATURE_COLS]
        if None in input_data_for_model or len(input_data_for_model) != len(FEATURE_COLS):
            return jsonify({"error": "Missing required production parameters."}), 400

        # Create a DataFrame for the prediction
        input_df = pd.DataFrame([input_data_for_model], columns=FEATURE_COLS)

        # Make the prediction
        predicted_grade = CLASSIFIER_MODEL.predict(input_df)[0]
        prediction_proba = np.max(CLASSIFIER_MODEL.predict_proba(input_df))

        # Define QMS action based on predicted grade
        if predicted_grade == 'A':
            severity = "LOW"
            action = "Routine inspection passed. Send fabric to finishing."
        elif predicted_grade == 'B':
            severity = "MEDIUM"
            action = "Quarantine fabric for secondary inspection (QC Checkpoint)."
        elif predicted_grade == 'C':
            severity = "CRITICAL"
            action = "IMMEDIATE STOPPAGE. Flag machine for maintenance review."
        else:
            severity = "UNKNOWN"
            action = "Prediction failed. Manual review required."

        # Format the result
        result = {
            "Line_ID": data.get('Line_ID', 'L-XX'),
            "Predicted_Grade": predicted_grade,
            "Severity": severity,
            "Confidence": round(prediction_proba, 2),
            "Recommended_Action": action
        }

        # Simulate logging the result to the factory system
        log_to_factory_system(result)

        return jsonify(result), 200

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        return jsonify({"error": str(e)}), 500

# --- 6. RUN SERVER ---

if __name__ == '__main__':
    # 1. Ensure the model is trained before running the server
    train_and_save_model()

    # 2. Run the Flask development server
    logging.info("Starting Flask API server on http://127.0.0.1:5000")
    # use_reloader=False prevents training the model twice on startup
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)