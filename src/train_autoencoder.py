import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import numpy as np
from data import prepare_data
from train_mlp import IMDBDataset # Reuse dataset
from sklearn.metrics import classification_report

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DEVICE = torch.device("cpu")

class Autoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim=128):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, encoding_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            nn.Sigmoid() # TF-IDF is non-negative, but not strictly [0,1] depending on norm. Usually Softmax or just Linear is better but Sigmoid + Tfidf with proper norm works ok for reconstruction.
            # Actually TF-IDF can be > 1. But standard is sparse. Let's use Linear output for reconstruction logic-wise or ReLU.
            # However, for this demo we'll use Linear.
        )
        # Separate classifier head
        self.classifier = nn.Sequential(
            nn.Linear(encoding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder_layer(encoded) # Call decoder logic
        return decoded
    
    def decode(self, z):
        return self.decoder(z)

    def classify(self, x):
        encoded = self.encoder(x)
        return self.classifier(encoded)

def train_autoencoder():
    print("Loading data for Autoencoder...")
    X_train, X_test, y_train, y_test, _ = prepare_data()
    input_dim = X_train.shape[1]
    
    train_dataset = IMDBDataset(X_train, y_train)
    test_dataset = IMDBDataset(X_test, y_test) # Used for final eval
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    model = Autoencoder(input_dim).to(DEVICE)
    
    # 1. Pre-train Autoencoder (Reconstruction)
    criterion_reconstruction = nn.MSELoss()
    optimizer_ae = optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=0.001)
    
    ae_epochs = 3
    print(f"Pre-training Autoencoder for {ae_epochs} epochs...")
    for epoch in range(ae_epochs):
        model.train()
        total_loss = 0
        for X_batch, _ in train_loader:
            X_batch = X_batch.to(DEVICE)
            optimizer_ae.zero_grad()
            encoded = model.encoder(X_batch)
            decoded = model.decoder(encoded)
            loss = criterion_reconstruction(decoded, X_batch)
            loss.backward()
            optimizer_ae.step()
            total_loss += loss.item()
        print(f"AE Epoch {epoch+1}/{ae_epochs}, Loss: {total_loss/len(train_loader):.4f}")
        
    # 2. Train Classifier Head (using frozen or fine-tuned encoder)
    # We will fine-tune everything for better performance
    criterion_cls = nn.BCELoss()
    optimizer_cls = optim.Adam(model.parameters(), lr=0.001) # Train all
    
    cls_epochs = 3
    print(f"Training Classifier Head for {cls_epochs} epochs...")
    for epoch in range(cls_epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer_cls.zero_grad()
            outputs = model.classify(X_batch).squeeze()
            loss = criterion_cls(outputs, y_batch)
            loss.backward()
            optimizer_cls.step()
            total_loss += loss.item()
        print(f"CLS Epoch {epoch+1}/{cls_epochs}, Loss: {total_loss/len(train_loader):.4f}")
        
    # Evaluate
    print("Evaluating Autoencoder Classifier...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model.classify(X_batch).squeeze()
            preds = (outputs > 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
            
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "autoencoder_model.pth"))
    
    print("Autoencoder Classification Report:")
    report = classification_report(all_labels, all_preds)
    print(report)
    
    with open(os.path.join(os.path.dirname(MODEL_DIR), "reports", "Autoencoder_report.txt"), "w") as f:
        f.write(f"Model: Autoencoder + Classifier\n\n")
        f.write(report)

if __name__ == "__main__":
    train_autoencoder()
