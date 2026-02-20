import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import joblib
from data import prepare_data
from evaluate import evaluate_model
from sklearn.metrics import classification_report

# Constants
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
DEVICE = torch.device("cpu") # Force CPU as per requirements

class IMDBDataset(Dataset):
    def __init__(self, X, y):
        # X is sparse matrix, convert to dense for simple MLP (or use sparse tensors if memory issue, but 5000 dim is fine)
        self.X = torch.FloatTensor(X.toarray())
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, dropout_rate=0.5):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, 256)
        self.fc3 = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out

def train_mlp():
    print("Loading data for MLP...")
    X_train, X_test, y_train, y_test, _ = prepare_data()
    
    input_dim = X_train.shape[1]
    print(f"Input dimension: {input_dim}")

    # Datasets
    train_dataset = IMDBDataset(X_train, y_train)
    test_dataset = IMDBDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Model
    model = MLP(input_dim).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 5
    print(f"Training MLP for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
        
    # Evaluate
    print("Evaluating MLP...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch).squeeze()
            preds = (outputs > 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
            
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "mlp_model.pth"))
    print("MLP model saved.")
    
    # Use helper to print report (mocking explicit evaluate calls or reusing parts)
    # We can just construct a dummy wrapper or call classification_report directly
    print("MLP Classification Report:")
    report = classification_report(all_labels, all_preds)
    print(report)
    
    # Save report
    with open(os.path.join(os.path.dirname(MODEL_DIR), "reports", "MLP_report.txt"), "w") as f:
        f.write(f"Model: MLP\n\n")
        f.write(report)

if __name__ == "__main__":
    train_mlp()
