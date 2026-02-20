import os
import re
import tarfile
import urllib.request
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from tqdm import tqdm

# Constants
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "tfidf_vectorizer.pkl")

def download_imdb():
    """Downloads the IMDB dataset if not already present."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    tar_path = os.path.join(DATA_DIR, "aclImdb_v1.tar.gz")

    if not os.path.exists(tar_path):
        print(f"Downloading IMDB dataset from {IMDB_URL}...")
        urllib.request.urlretrieve(IMDB_URL, tar_path)
        print("Download complete.")
    else:
        print("Dataset already downloaded.")
    return tar_path

def load_from_tar(tar_path, subset_size=None):
    """Loads content directly from tarfile into DataFrame."""
    data = {"text": [], "sentiment": [], "split": []}
    print("Reading data from tarfile...")
    
    pos_count = 0
    neg_count = 0
    target_per_class = subset_size // 2 if subset_size else float('inf')
    
    with tarfile.open(tar_path, "r:gz") as tar:
        # Filter for train/test files
        for member in tqdm(tar, desc="Scanning tarfile"):
            if not member.isfile():
                continue
            
            # check path pattern: aclImdb/train/pos/123_10.txt
            parts = member.name.split('/')
            if len(parts) > 3 and parts[2] in ['pos', 'neg'] and parts[1] in ['train', 'test']:
                split = parts[1]
                sentiment_label = parts[2]
                sentiment = 1 if sentiment_label == 'pos' else 0
                
                # Check quota
                if sentiment_label == 'pos' and pos_count >= target_per_class:
                    continue
                if sentiment_label == 'neg' and neg_count >= target_per_class:
                    continue
                
                f = tar.extractfile(member)
                if f:
                    content = f.read().decode('utf-8', errors='ignore')
                    data['text'].append(content)
                    data['sentiment'].append(sentiment)
                    data['split'].append(split)
                    
                    if sentiment_label == 'pos':
                        pos_count += 1
                    else:
                        neg_count += 1
            
            if subset_size and (pos_count + neg_count) >= subset_size:
                print(f"Reached subset size of {subset_size} ({pos_count} pos, {neg_count} neg)")
                break
                
    return pd.DataFrame(data)

def clean_text(text, remove_stopwords=True):
    """
    Performs text cleaning.
    """
    try:
        # HTML stripping
        text = BeautifulSoup(text, "html.parser").get_text()
        
        # Lowercasing and regex cleaning
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        
        if remove_stopwords:
            # Hardcoded English stopwords to avoid NLTK issues in this environment
            stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"}
            words = text.split()
            text = " ".join([w for w in words if w not in stop_words])
            
        return text
    except Exception as e:
        print(f"Error in clean_text: {e}")
        return text

def prepare_data(subset_size=None):
    """Main pipeline to download, load, clean, and vectorize data."""
    
    # 1. Download
    tar_path = download_imdb()
    
    # 2. Load Data (or load processed if exists matches settings)
    if os.path.exists(PROCESSED_DATA_PATH) and subset_size is None:
        print("Loading processed data from disk...")
        df = pd.read_pickle(PROCESSED_DATA_PATH)
    else:
        print("Loading raw data from tarball...")
        df = load_from_tar(tar_path, subset_size)
        
        print("Cleaning text...")
        # tqdm.pandas() # Removed to avoid complexity
        # df['cleaned_text'] = df['text'].progress_apply(clean_text)
        df['cleaned_text'] = df['text'].apply(clean_text)
        
        print("Saving processed data...")
        df.to_pickle(PROCESSED_DATA_PATH)
    
    # 3. Vectorization
    print("Vectorizing data (TF-IDF)...")
    
    # Split into train and test
    if subset_size is not None:
        print("Subset mode: Ignoring directory split, performing random split...")
        from sklearn.model_selection import train_test_split
        # Stratify if possible, but subset might be small
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    else:
        train_df = df[df['split'] == 'train']
        test_df = df[df['split'] == 'test']
        
        if len(train_df) == 0 and len(test_df) > 0:
             print("Loaded data has missing train split. Splitting randomly...")
             from sklearn.model_selection import train_test_split
             train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    # Ensure Train is not empty
    if len(train_df) == 0:
         raise ValueError("Train set is empty! Cannot vectorise.")
    
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    print("Fitting vectorizer on training data...")
    X_train = vectorizer.fit_transform(train_df['cleaned_text'])
    y_train = train_df['sentiment'].values
    
    print("Transforming test data...")
    X_test = vectorizer.transform(test_df['cleaned_text'])
    y_test = test_df['sentiment'].values
    
    print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
    
    # Save vectorizer
    if not os.path.exists(os.path.dirname(VECTORIZER_PATH)):
        os.makedirs(os.path.dirname(VECTORIZER_PATH))
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Vectorizer saved to {VECTORIZER_PATH}")
    
    return X_train, X_test, y_train, y_test, df

if __name__ == "__main__":
    import traceback
    try:
        # Allow CLI arg for subset
        import sys
        subset = int(sys.argv[1]) if len(sys.argv) > 1 else None
        
        X_train, X_test, y_train, y_test, df = prepare_data(subset)
        print("Data preparation complete.")
        print(f"Shape of X_train: {X_train.shape}")
        print(f"Shape of y_train: {y_train.shape}")
        print(f"Shape of X_test: {X_test.shape}")
    except Exception:
        traceback.print_exc()
