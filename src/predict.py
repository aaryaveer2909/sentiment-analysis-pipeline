import argparse
import os
import joblib
import numpy as np
from data import clean_text

# Constants
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

def load_vectorizer():
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(f"Vectorizer not found at {VECTORIZER_PATH}. Run data.py first.")
    return joblib.load(VECTORIZER_PATH)

def predict(text, model_type="nb"):
    # Preprocess
    print(f"Input: {text}")
    cleaned = clean_text(text)
    
    # Vectorize
    vectorizer = load_vectorizer()
    vector = vectorizer.transform([cleaned])
    
    # Load Model and Predict
    if model_type in ["nb", "svm"]:
        model_path = os.path.join(MODEL_DIR, f"{model_type}_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_type} not found at {model_path}. Run train_baselines.py first.")
        
        model = joblib.load(model_path)
        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0][1] if hasattr(model, "predict_proba") else 0.5 
        
        if model_type == "svm" and not hasattr(model, "predict_proba"):
             score = model.decision_function(vector)[0]
             prob = 1 / (1 + np.exp(-score))
             
    elif model_type in ["mlp", "autoencoder"]:
        import torch
        from train_mlp import MLP
        from train_autoencoder import Autoencoder
        DEVICE = torch.device("cpu")
        
        input_dim = len(vectorizer.get_feature_names_out())
        dense_vector = torch.FloatTensor(vector.toarray()).to(DEVICE)
        
        if model_type == "mlp":
            model = MLP(input_dim).to(DEVICE)
            model_path = os.path.join(MODEL_DIR, "mlp_model.pth")
        else:
            model = Autoencoder(input_dim).to(DEVICE)
            model_path = os.path.join(MODEL_DIR, "autoencoder_model.pth")
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_type} not found at {model_path}. Run train_{model_type}.py first.")
            
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        with torch.no_grad():
            if model_type == "mlp":
                output = model(dense_vector)
            else:
                output = model.classify(dense_vector)
            
            prob = output.item()
            prediction = 1 if prob > 0.5 else 0
            
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    sentiment = "POSITIVE" if prediction == 1 else "NEGATIVE"
    print(f"Model: {model_type}")
    print(f"Sentiment: {sentiment} (Confidence: {prob:.4f})")
    return sentiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict sentiment from text.")
    parser.add_argument("text", type=str, help="Text to analyze")
    parser.add_argument("--model", type=str, default="nb", choices=["nb", "svm", "mlp", "autoencoder"], help="Model to use")
    
    args = parser.parse_args()
    predict(args.text, args.model)
