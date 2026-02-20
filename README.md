# Sentiment Analysis with Deep Learning and Classical Machine Learning

## Project Overview
This project implements an end-to-end Sentiment Analysis system using the IMDB movie reviews dataset. It compares the performance of classical Machine Learning models (Naive Bayes, SVM) with modern Deep Learning architectures (MLP, Autoencoder-based classification). The goal is to classify movie reviews as either **POSITIVE** or **NEGATIVE**.

## Problem Statement
Sentiment analysis is a fundamental NLP task. While modern Transformers (BERT, GPT) perform exceptionally well, understanding the fundamentals of text representation (TF-IDF) and how simpler Deep Learning architectures (MLP, Autoencoders) compare to strong baselines (SVM, NB) is crucial for a deep understanding of ML. This project explores these trade-offs.

## Models Implemented
1.  **Naive Bayes (MultinomialNB)**: A probabilistic baseline that works surprisingly well for text.
2.  **Support Vector Machine (SVM)**: A robust linear classifier (SGD) optimized for high-dimensional sparse data.
3.  **Feed-Forward Neural Network (MLP)**: A PyTorch-based Deep Neural Network using Dropout for regularization.
4.  **Autoencoder-based Classifier**: A deep learning model that first learns to compress and reconstruct the input features (unsupervised learning) before being used for classification.

## Evaluation Metrics
- **Accuracy**: Overall percentage of correct predictions.
- **F1-Score**: Harmonic mean of precision and recall.
- **Confusion Matrix**: Visual breakdown of True Positives, False Positives, etc.

## Installation
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Download and Process Data
The system automatically handles data downloading and preprocessing.
```bash
python src/data.py
```
*Note: This might take a few minutes on the first run to download the IMDB dataset.*

### 2. Train Baselines
Train Naive Bayes and SVM models.
```bash
python src/train_baselines.py
```

### 3. Train Deep Learning Models
Train the MLP model:
```bash
python src/train_mlp.py
```

Train the Autoencoder model:
```bash
python src/train_autoencoder.py
```

### 4. Evaluate Approaches
Run the evaluation script to see a comparison of all trained models:
```bash
python src/evaluate.py
```

### 5. Single Prediction (CLI)
Make a prediction on new text:
```bash
python src/predict.py "The movie was absolutely fantastic, I loved every moment!"
```

## Skills Demonstrated
- **Data Engineering**: Text cleaning, TF-IDF vectorization, N-gram feature engineering.
- **Classical ML**: Scikit-learn pipelines, model persistence.
- **Deep Learning**: PyTorch model architecture design, custom Datasets, training loops, Autoencoders.
- **Software Engineering**: Modular code structure, CLI design, type hinting.

