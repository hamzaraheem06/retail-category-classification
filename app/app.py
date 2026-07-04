import os
import sys
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import clean_text

app = Flask(__name__, static_folder='templates/stattic', static_url_path='/static')

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
loaded_models = {}

# Load all available models at startup
def load_models():
    global loaded_models
    if not os.path.exists(MODELS_DIR):
        print("Models directory not found. Please run src/train.py first.")
        return
    
    for file in os.listdir(MODELS_DIR):
        if file.endswith('.pkl'):
            model_name = file.replace('.pkl', '')
            try:
                loaded_models[model_name] = joblib.load(os.path.join(MODELS_DIR, file))
                print(f"Loaded model: {model_name}")
            except Exception as e:
                print(f"Error loading {file}: {e}")

load_models()

@app.route('/')
def home():
    return render_template('index.html', models=list(loaded_models.keys()))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        title = data.get('title', '').strip()
        description = data.get('description', '').strip()
        model_name = data.get('model', '').strip()

        # Edge Case: Empty inputs
        if not title and not description:
            return jsonify({"error": "Please provide at least a product title or description."}), 400

        if model_name not in loaded_models:
            return jsonify({"error": "Invalid model selected."}), 400

        # Prepare text (Sanitize & Preprocess)
        combined_text = clean_text(title + " " + description)
        
        if not combined_text:
            return jsonify({"error": "Input contains only stopwords or HTML. Please provide meaningful text."}), 400

        # Predict
        model = loaded_models[model_name]
        probas = model.predict_proba([combined_text])[0]
        
        # Get Top 3
        top_3_idx = np.argsort(probas)[::-1][:3]
        top_3 = [
            {"category": str(model.classes_[i]), "confidence": float(probas[i])}
            for i in top_3_idx
        ]

        return jsonify({
            "top_prediction": top_3[0],
            "top_3": top_3
        })

    except Exception as e:
        print(f"Server Error: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500

if __name__ == '__main__':
    app.run(debug=True)