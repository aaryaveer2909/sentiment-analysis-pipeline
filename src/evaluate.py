import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """Plots and saves confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
    plt.close()

def evaluate_model(model, X_test, y_test, model_name, report_dir="reports"):
    """
    Evaluates a trained model and saves metrics.
    """
    if not os.path.exists(report_dir):
        os.makedirs(report_dir)
        
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"--- Evaluation for {model_name} ---")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(report)
    
    # Save report
    report_path = os.path.join(report_dir, f"{model_name}_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)
    
    # Plot Confusion Matrix
    cm_path = os.path.join(report_dir, f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, title=f"Confusion Matrix - {model_name}", save_path=cm_path)
    
    return acc

def evaluate_all_models():
    """Evaluates all trained models found in the models directory."""
    from data import prepare_data
    from train_mlp import MLP
    from train_autoencoder import Autoencoder
    
    # Load Data
    print("Loading test data...")
    _, X_test, _, y_test, _ = prepare_data()
    # Convert for PyTorch
    import torch
    DEVICE = torch.device("cpu")
    # Dense for DL
    X_test_dense = torch.FloatTensor(X_test.toarray()).to(DEVICE)
    y_test_tensor = torch.FloatTensor(y_test)
    
    MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")

    # 1. Naive Bayes
    nb_path = os.path.join(MODEL_DIR, "nb_model.pkl")
    if os.path.exists(nb_path):
        import joblib
        print("\nEvaluating Naive Bayes...")
        nb_model = joblib.load(nb_path)
        evaluate_model(nb_model, X_test, y_test, "Naive_Bayes", REPORT_DIR)

    # 2. SVM
    svm_path = os.path.join(MODEL_DIR, "svm_model.pkl")
    if os.path.exists(svm_path):
        import joblib
        print("\nEvaluating SVM...")
        svm_model = joblib.load(svm_path)
        evaluate_model(svm_model, X_test, y_test, "SVM", REPORT_DIR)
        
    # 3. MLP
    mlp_path = os.path.join(MODEL_DIR, "mlp_model.pth")
    if os.path.exists(mlp_path):
        print("\nEvaluating MLP...")
        input_dim = X_test.shape[1]
        model = MLP(input_dim).to(DEVICE)
        model.load_state_dict(torch.load(mlp_path, map_location=DEVICE))
        model.eval()
        
        with torch.no_grad():
            outputs = model(X_test_dense).squeeze()
            preds = (outputs > 0.5).float().cpu().numpy()
            
        acc = accuracy_score(y_test, preds)
        print(f"MLP Accuracy: {acc:.4f}")
        report = classification_report(y_test, preds)
        print(report)
        
        with open(os.path.join(REPORT_DIR, "MLP_final_report.txt"), "w") as f:
            f.write("Model: MLP\n\n" + report)
            
    # 4. Autoencoder
    ae_path = os.path.join(MODEL_DIR, "autoencoder_model.pth")
    if os.path.exists(ae_path):
        print("\nEvaluating Autoencoder Classifier...")
        input_dim = X_test.shape[1]
        model = Autoencoder(input_dim).to(DEVICE)
        model.load_state_dict(torch.load(ae_path, map_location=DEVICE))
        model.eval()
        
        with torch.no_grad():
            outputs = model.classify(X_test_dense).squeeze()
            preds = (outputs > 0.5).float().cpu().numpy()
            
        acc = accuracy_score(y_test, preds)
        print(f"Autoencoder Accuracy: {acc:.4f}")
        report = classification_report(y_test, preds)
        print(report)
        
        with open(os.path.join(REPORT_DIR, "Autoencoder_final_report.txt"), "w") as f:
            f.write("Model: Autoencoder\n\n" + report)

if __name__ == "__main__":
    evaluate_all_models()
