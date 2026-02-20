import os
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import SGDClassifier
from data import prepare_data
from evaluate import evaluate_model

# Constants
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

def train_and_evaluate_baselines():
    # Load data
    print("Loading data...")
    X_train, X_test, y_train, y_test, _ = prepare_data()
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 1. Naive Bayes
    print("\nTraining Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    
    evaluate_model(nb_model, X_test, y_test, "Naive_Bayes")
    
    nb_path = os.path.join(MODEL_DIR, "nb_model.pkl")
    joblib.dump(nb_model, nb_path)
    print(f"Naive Bayes model saved to {nb_path}")

    # 2. SVM (SGDClassifier is efficient for sparse data)
    print("\nTraining SVM (SGDClassifier)...")
    svm_model = SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, random_state=42)
    svm_model.fit(X_train, y_train)
    
    evaluate_model(svm_model, X_test, y_test, "SVM")
    
    svm_path = os.path.join(MODEL_DIR, "svm_model.pkl")
    joblib.dump(svm_model, svm_path)
    print(f"SVM model saved to {svm_path}")

if __name__ == "__main__":
    train_and_evaluate_baselines()
