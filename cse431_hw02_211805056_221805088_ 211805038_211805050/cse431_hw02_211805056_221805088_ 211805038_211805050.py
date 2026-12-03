"""
Step 5: Level 2 (Roof/Meta) NLP Model
CSE431 - NLP Final Project

This script implements the NLP-based command classification using:
1. Word Embedding: Mean of Word2Vec vectors + TF-IDF weighting (from Project 1)
2. Sentence Embedding: SBERT (2 original + 2 multilingual models)
3. SBERT Fine-tuning on the best performing model
4. Confidence Score Features from prediction logs
5. Multiple classifiers: MLP (ANN), Decision Tree, Random Forest, KNN

Feature Vector: X = [Text Embedding | Confidence Features]
"""

import os
import json
import warnings
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

# ML Libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)

# Classifiers
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
# SVM removed - too slow with large SBERT embeddings
# XGBoost removed - incompatibility with Python 3.13 + scikit-learn 1.7

# Text Embeddings
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer

# Word2Vec
from gensim.models import Word2Vec

import joblib

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
PREDICTION_LOGS_DIR = PROJECT_ROOT / "prediction_logs_v2"  # Use v2 with per-segment logs
OUTPUT_DIR = PROJECT_ROOT / "nlp_results"
COMMANDS_TR = PROJECT_ROOT / "TR_Commands.xlsx"
COMMANDS_EN = PROJECT_ROOT / "EN_Commands.xlsx"

# Word2Vec models from Project 1 (Turkish)
WORD2VEC_MODEL_PATH = PROJECT_ROOT / "smart_home_word2vec.model"
WORD2VEC_PHRASES_MODEL_PATH = PROJECT_ROOT / "smart_home_word2vec_phrases.model"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# SBERT Models to evaluate (2 original + 2 multilingual as required by Project 2.txt)
SBERT_MODELS = {
    # Original English models
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
    # Multilingual models (for both TR and EN)
    "paraphrase-multilingual-MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "distiluse-base-multilingual-cased-v2": "sentence-transformers/distiluse-base-multilingual-cased-v2",
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_command_map(xlsx_path: Path):
    """Load label to command text mapping."""
    label_map = {0: "silence"}
    if xlsx_path.exists():
        df = pd.read_excel(xlsx_path)
        for _, row in df.iterrows():
            try:
                idx = int(row.iloc[0])
                txt = str(row.iloc[1]).strip()
                label_map[idx] = txt
            except:
                continue
    return label_map


def load_prediction_logs(logs_dir: Path):
    """Load all prediction log files."""
    logs = []
    for log_file in logs_dir.glob("*.json"):
        with open(log_file, 'r', encoding='utf-8') as f:
            logs.append(json.load(f))
    return logs


def extract_confidence_features(predictions):
    """
    Extract confidence-based features from prediction windows.
    
    Features (as specified in instructions):
    - non_silence_count: number of non-silence windows
    - non_silence_ratio: ratio of non-silence windows
    - mean_p_non_silence: mean confidence of non-silence predictions
    - max_p_non_silence: max confidence of non-silence predictions
    - std_p_non_silence: std of non-silence confidences
    - top_command_ratio: ratio of most frequent command (excluding silence)
    - transition_count: how often the predicted class changes
    - entropy: prediction entropy
    """
    if not predictions:
        return np.zeros(8)
    
    labels = [p['pred_label'] for p in predictions]
    confidences = [p['confidence'] for p in predictions]
    
    # Non-silence stats
    non_silence_mask = [l != 0 for l in labels]
    non_silence_count = sum(non_silence_mask)
    non_silence_ratio = non_silence_count / len(predictions) if predictions else 0
    
    non_silence_confs = [c for c, m in zip(confidences, non_silence_mask) if m]
    
    if non_silence_confs:
        mean_p = np.mean(non_silence_confs)
        max_p = np.max(non_silence_confs)
        std_p = np.std(non_silence_confs)
    else:
        mean_p, max_p, std_p = 0, 0, 0
    
    # Top command ratio (excluding silence)
    non_silence_labels = [l for l in labels if l != 0]
    if non_silence_labels:
        counter = Counter(non_silence_labels)
        most_common_count = counter.most_common(1)[0][1]
        top_command_ratio = most_common_count / len(non_silence_labels)
    else:
        top_command_ratio = 0
    
    # Transition count
    transitions = sum(1 for i in range(1, len(labels)) if labels[i] != labels[i-1])
    
    # Entropy of predictions
    if non_silence_labels:
        counter = Counter(non_silence_labels)
        probs = np.array(list(counter.values())) / len(non_silence_labels)
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
    else:
        entropy = 0
    
    return np.array([
        non_silence_count,
        non_silence_ratio,
        mean_p,
        max_p,
        std_p,
        top_command_ratio,
        transitions,
        entropy
    ])


def get_predicted_texts(predictions, label_map):
    """Get concatenated predicted command texts (for text embedding)."""
    texts = []
    for p in predictions:
        if p['pred_label'] != 0:  # Exclude silence
            text = p.get('pred_text', label_map.get(p['pred_label'], ''))
            if text and text != 'silence':
                texts.append(text)
    return ' '.join(texts) if texts else ''


def get_dominant_command(predictions, label_map):
    """Get the most frequently predicted command (excluding silence)."""
    non_silence = [p['pred_label'] for p in predictions if p['pred_label'] != 0]
    if not non_silence:
        return 0, ''
    
    counter = Counter(non_silence)
    dominant_label = counter.most_common(1)[0][0]
    dominant_text = label_map.get(dominant_label, f'class_{dominant_label}')
    
    return dominant_label, dominant_text


# =============================================================================
# WORD EMBEDDING (Project 1 Approach: Word2Vec + TF-IDF Weighting)
# =============================================================================

class Word2VecEmbeddingExtractor:
    """
    Word Embedding approach from Project 1:
    - Uses pre-trained/fine-tuned Word2Vec model
    - Computes sentence embedding as TF-IDF weighted mean of word vectors
    """
    
    def __init__(self, model_path=None, vector_size=400):
        self.model = None
        self.vector_size = vector_size
        self.tfidf = TfidfVectorizer()
        self.word_to_idf = {}
        self.fitted = False
        
        # Try to load Word2Vec model
        if model_path and Path(model_path).exists():
            print(f"  Loading Word2Vec model from: {model_path}")
            try:
                self.model = Word2Vec.load(str(model_path))
                self.vector_size = self.model.wv.vector_size
                print(f"  Word2Vec loaded: vocab={len(self.model.wv)}, dim={self.vector_size}")
            except Exception as e:
                print(f"  [WARN] Failed to load Word2Vec: {e}")
                self.model = None
    
    def fit(self, texts):
        """Fit TF-IDF on corpus to get IDF weights."""
        valid_texts = [t if t else ' ' for t in texts]
        self.tfidf.fit(valid_texts)
        
        # Create word to IDF mapping
        vocab = self.tfidf.vocabulary_
        idf_values = self.tfidf.idf_
        self.word_to_idf = {word: idf_values[idx] for word, idx in vocab.items()}
        self.fitted = True
    
    def _get_sentence_vector(self, sentence):
        """
        Compute sentence vector as TF-IDF weighted mean of word vectors.
        This is the approach from Project 1.
        """
        if not sentence or not self.model:
            return np.zeros(self.vector_size)
        
        words = sentence.lower().split()
        word_vectors = []
        weights = []
        
        for word in words:
            if word in self.model.wv:
                word_vectors.append(self.model.wv[word])
                # Use IDF as weight (default to 1.0 if word not in IDF map)
                weight = self.word_to_idf.get(word, 1.0)
                weights.append(weight)
        
        if not word_vectors:
            return np.zeros(self.vector_size)
        
        # Compute TF-IDF weighted mean
        weights = np.array(weights)
        word_vectors = np.array(word_vectors)
        weighted_sum = np.sum(word_vectors * weights.reshape(-1, 1), axis=0)
        weighted_mean = weighted_sum / (np.sum(weights) + 1e-10)
        
        return weighted_mean
    
    def transform(self, texts):
        """Transform texts to Word2Vec TF-IDF weighted embeddings."""
        embeddings = []
        for text in texts:
            vec = self._get_sentence_vector(text)
            embeddings.append(vec)
        return np.array(embeddings)


class TFIDFEmbeddingExtractor:
    """Fallback TF-IDF sparse embedding (if Word2Vec not available)."""
    
    def __init__(self, max_features=500):
        self.tfidf = TfidfVectorizer(max_features=max_features)
        self.fitted = False
    
    def fit(self, texts):
        """Fit TF-IDF vectorizer on corpus."""
        valid_texts = [t if t else ' ' for t in texts]
        self.tfidf.fit(valid_texts)
        self.fitted = True
    
    def transform(self, texts):
        """Transform texts to TF-IDF vectors."""
        valid_texts = [t if t else ' ' for t in texts]
        return self.tfidf.transform(valid_texts).toarray()


# =============================================================================
# SENTENCE EMBEDDING (SBERT)
# =============================================================================

class SBERTEmbeddingExtractor:
    """Sentence-BERT embedding extractor."""
    
    def __init__(self, model_name):
        print(f"  Loading SBERT model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def transform(self, texts):
        """Transform texts to sentence embeddings."""
        valid_texts = [t if t else ' ' for t in texts]
        return self.model.encode(valid_texts, show_progress_bar=False)
    
    def get_model(self):
        """Return the underlying SentenceTransformer model."""
        return self.model


# =============================================================================
# SBERT FINE-TUNING
# =============================================================================

def create_training_pairs(texts, labels, label_map):
    """
    Create training pairs for SBERT fine-tuning.
    Pairs with same label have high similarity, different labels have low similarity.
    """
    examples = []
    label_to_texts = {}
    
    # Group texts by label
    for text, label in zip(texts, labels):
        if label not in label_to_texts:
            label_to_texts[label] = []
        if text.strip():
            label_to_texts[label].append(text)
    
    # Create positive pairs (same label)
    for label, text_list in label_to_texts.items():
        if len(text_list) >= 2:
            for i in range(min(len(text_list) - 1, 5)):  # Limit pairs per label
                examples.append(InputExample(
                    texts=[text_list[i], text_list[i+1]], 
                    label=0.9  # High similarity
                ))
    
    # Create negative pairs (different labels)
    labels_list = list(label_to_texts.keys())
    for i in range(len(labels_list)):
        for j in range(i + 1, min(i + 3, len(labels_list))):  # Limit negative pairs
            if label_to_texts[labels_list[i]] and label_to_texts[labels_list[j]]:
                examples.append(InputExample(
                    texts=[label_to_texts[labels_list[i]][0], 
                           label_to_texts[labels_list[j]][0]], 
                    label=0.1  # Low similarity
                ))
    
    return examples


def fine_tune_sbert(model_name, texts, labels, label_map, output_path, epochs=2):
    """
    Fine-tune SBERT model on the command classification task.
    Reference: https://sbert.net/docs/sentence_transformer/training_overview.html
    """
    print(f"\n  Fine-tuning SBERT: {model_name}")
    
    # Load model
    model = SentenceTransformer(model_name)
    
    # Create training examples
    train_examples = create_training_pairs(texts, labels, label_map)
    
    if len(train_examples) < 10:
        print(f"  [WARN] Not enough training pairs ({len(train_examples)}), skipping fine-tuning")
        return model
    
    print(f"  Created {len(train_examples)} training pairs")
    
    # Create dataloader
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    
    # Use CosineSimilarityLoss for sentence similarity
    train_loss = losses.CosineSimilarityLoss(model)
    
    # Fine-tune
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=str(output_path),
        show_progress_bar=True
    )
    
    print(f"  Fine-tuned model saved to: {output_path}")
    
    return model


# =============================================================================
# DATASET PREPARATION
# =============================================================================

def prepare_dataset(logs, label_map, embedding_type='word2vec', 
                    word2vec_path=None, sbert_model=None, language='TR'):
    """
    Prepare dataset from prediction logs.
    
    Args:
        logs: List of prediction log dictionaries
        label_map: Label to text mapping
        embedding_type: 'word2vec', 'tfidf', or 'sbert'
        word2vec_path: Path to Word2Vec model (for word2vec type)
        sbert_model: SBERT model name or SentenceTransformer instance
        language: 'TR' or 'EN'
    
    Returns:
        X: Feature matrix [text_embedding | confidence_features]
        y: Target labels
        extractor: The embedding extractor used
        texts: List of predicted texts
    """
    texts = []
    confidence_features = []
    labels = []
    
    for log in logs:
        predictions = log['predictions']
        
        # Get predicted texts for embedding
        text = get_predicted_texts(predictions, label_map)
        texts.append(text)
        
        # Extract confidence features
        conf_feat = extract_confidence_features(predictions)
        confidence_features.append(conf_feat)
        
        # Target: Use the TRUE label for this segment
        # New format: 'true_label' (single value) for per-segment logs
        # Old format: 'true_labels' (list) - use most common if still using old format
        if 'true_label' in log:
            true_label = log['true_label']
        elif 'true_labels' in log:
            # Fallback for old format - use most common
            true_labels = log['true_labels']
            true_label = Counter(true_labels).most_common(1)[0][0] if true_labels else 0
        else:
            true_label = 0
        labels.append(true_label)
    
    # Convert to arrays
    confidence_features = np.array(confidence_features)
    
    # Get text embeddings based on type
    if embedding_type == 'word2vec':
        # Use Word2Vec from Project 1 (for Turkish)
        extractor = Word2VecEmbeddingExtractor(word2vec_path)
        extractor.fit(texts)
        text_embeddings = extractor.transform(texts)
        
    elif embedding_type == 'tfidf':
        # Fallback TF-IDF
        extractor = TFIDFEmbeddingExtractor(max_features=500)
        extractor.fit(texts)
        text_embeddings = extractor.transform(texts)
        
    elif embedding_type == 'sbert':
        # SBERT embedding
        if isinstance(sbert_model, SentenceTransformer):
            extractor = type('SBERTExtractor', (), {
                'model': sbert_model,
                'transform': lambda self, t: self.model.encode(
                    [x if x else ' ' for x in t], show_progress_bar=False
                )
            })()
        else:
            extractor = SBERTEmbeddingExtractor(sbert_model)
        text_embeddings = extractor.transform(texts)
    else:
        raise ValueError(f"Unknown embedding type: {embedding_type}")
    
    # Concatenate: X = [Text Embedding | Confidence Features]
    X = np.hstack([text_embeddings, confidence_features])
    y = np.array(labels)
    
    print(f"  Dataset: {X.shape[0]} samples, {X.shape[1]} features "
          f"(text: {text_embeddings.shape[1]}, conf: {confidence_features.shape[1]})")
    
    return X, y, extractor, texts


# =============================================================================
# MODEL TRAINING
# =============================================================================

def get_classifiers():
    """
    Define classifiers with hyperparameter grids.
    As required by Project 2.txt:
    - At least 1 ANN/MLP
    - At least 3 traditional ML (Decision Tree, Random Forest, KNN)
    """
    return {
        # Deep Learning: MLP (ANN)
        'MLP': {
            'model': MLPClassifier(max_iter=500, random_state=RANDOM_STATE, early_stopping=True),
            'params': {
                'hidden_layer_sizes': [(100,), (100, 50), (100, 50, 25)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate_init': [0.001, 0.01],
            }
        },
        # Traditional ML: Decision Tree
        'DecisionTree': {
            'model': DecisionTreeClassifier(random_state=RANDOM_STATE),
            'params': {
                'max_depth': [5, 10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
            }
        },
        # Traditional ML: Random Forest
        'RandomForest': {
            'model': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
            }
        },
        # Traditional ML: K-Nearest Neighbors
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan'],
            }
        },
    }


def train_and_evaluate(X, y, classifier_name, model_info, output_dir):
    """Train classifier with hyperparameter tuning and evaluate."""
    
    # Filter out classes with too few samples
    label_counts = Counter(y)
    valid_labels = {label for label, count in label_counts.items() if count >= 2}
    
    if len(valid_labels) < len(label_counts):
        mask = np.array([label in valid_labels for label in y])
        X = X[mask]
        y = y[mask]
        print(f"    (Filtered to {len(valid_labels)} classes with >=2 samples)")
    
    if len(X) < 10:
        raise ValueError("Not enough samples for training")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
        )
    except ValueError:
        # Fallback without stratification if some classes have only 1 sample
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    
    # Create pipeline with scaling
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', model_info['model'])
    ])
    
    # Prepare param grid with 'clf__' prefix
    param_grid = {f'clf__{k}': v for k, v in model_info['params'].items()}
    
    # Grid search with cross-validation
    cv_folds = min(3, len(np.unique(y_train)))  # Ensure enough samples per fold
    grid_search = GridSearchCV(
        pipe, param_grid, cv=cv_folds, scoring='f1_macro', n_jobs=-1, verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model predictions
    y_pred = grid_search.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    results = {
        'classifier': classifier_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_macro': f1,
        'best_params': grid_search.best_params_,
        'cv_best_score': grid_search.best_score_,
    }
    
    # Save model
    model_path = output_dir / f"{classifier_name}_model.joblib"
    joblib.dump({
        'model': grid_search.best_estimator_,
        'label_encoder': le,
        'results': results
    }, model_path)
    
    return results, grid_search.best_estimator_


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def process_language(language: str, logs_dir: Path, output_dir: Path, 
                     word2vec_path: Path = None):
    """Process a single language with all embedding and classifier combinations."""
    
    print(f"\n{'='*70}")
    print(f"Processing {language}")
    print(f"{'='*70}")
    
    # Load data
    logs = load_prediction_logs(logs_dir)
    if not logs:
        print(f"[WARN] No logs found for {language}")
        return [], None
    
    print(f"Loaded {len(logs)} prediction logs")
    
    # Load command map
    if language == "TR":
        label_map = load_command_map(COMMANDS_TR)
    else:
        label_map = load_command_map(COMMANDS_EN)
    
    all_results = []
    best_sbert_result = {'f1_macro': 0, 'model_name': None}
    
    classifiers = get_classifiers()
    
    # =========================================================================
    # Method 1: Word Embedding (Word2Vec + TF-IDF weighting) - From Project 1
    # =========================================================================
    print(f"\n--- Word Embedding (Word2Vec from Project 1) ---")
    
    if word2vec_path and word2vec_path.exists():
        try:
            X_w2v, y, _, texts = prepare_dataset(
                logs, label_map, embedding_type='word2vec', 
                word2vec_path=word2vec_path, language=language
            )
            
            w2v_dir = output_dir / "word2vec_embedding"
            w2v_dir.mkdir(parents=True, exist_ok=True)
            
            for clf_name, clf_info in classifiers.items():
                print(f"  Training {clf_name}...", end=' ')
                try:
                    results, _ = train_and_evaluate(X_w2v, y, clf_name, clf_info, w2v_dir)
                    results['language'] = language
                    results['embedding'] = 'Word2Vec+TF-IDF'
                    all_results.append(results)
                    print(f"F1={results['f1_macro']:.4f}")
                except Exception as e:
                    print(f"ERROR: {e}")
        except Exception as e:
            print(f"  [ERROR] Word2Vec embedding failed: {e}")
            print(f"  Falling back to TF-IDF only...")
    else:
        print(f"  [INFO] Word2Vec model not found at {word2vec_path}")
        print(f"  Using TF-IDF fallback for {language}")
    
    # Fallback to pure TF-IDF if Word2Vec not available
    print(f"\n--- Word Embedding (TF-IDF fallback) ---")
    try:
        X_tfidf, y, _, texts = prepare_dataset(
            logs, label_map, embedding_type='tfidf', language=language
        )
        
        tfidf_dir = output_dir / "tfidf_embedding"
        tfidf_dir.mkdir(parents=True, exist_ok=True)
        
        for clf_name, clf_info in classifiers.items():
            print(f"  Training {clf_name}...", end=' ')
            try:
                results, _ = train_and_evaluate(X_tfidf, y, clf_name, clf_info, tfidf_dir)
                results['language'] = language
                results['embedding'] = 'TF-IDF'
                all_results.append(results)
                print(f"F1={results['f1_macro']:.4f}")
            except Exception as e:
                print(f"ERROR: {e}")
    except Exception as e:
        print(f"  [ERROR] TF-IDF embedding failed: {e}")
    
    # =========================================================================
    # Method 2: Sentence Embedding (SBERT) - Multiple models
    # =========================================================================
    # Determine which SBERT models to use based on language
    if language == "TR":
        # For Turkish, use only multilingual models
        sbert_models_to_use = {
            k: v for k, v in SBERT_MODELS.items() 
            if 'multilingual' in k
        }
    else:
        # For English, use all models
        sbert_models_to_use = SBERT_MODELS
    
    for sbert_name, sbert_path in sbert_models_to_use.items():
        print(f"\n--- SBERT: {sbert_name} ---")
        
        try:
            X_sbert, y, extractor, texts = prepare_dataset(
                logs, label_map, embedding_type='sbert', 
                sbert_model=sbert_path, language=language
            )
            
            sbert_dir = output_dir / f"sbert_{sbert_name}"
            sbert_dir.mkdir(parents=True, exist_ok=True)
            
            for clf_name, clf_info in classifiers.items():
                print(f"  Training {clf_name}...", end=' ')
                try:
                    results, _ = train_and_evaluate(X_sbert, y, clf_name, clf_info, sbert_dir)
                    results['language'] = language
                    results['embedding'] = f'SBERT-{sbert_name}'
                    all_results.append(results)
                    print(f"F1={results['f1_macro']:.4f}")
                    
                    # Track best SBERT for fine-tuning
                    if results['f1_macro'] > best_sbert_result['f1_macro']:
                        best_sbert_result = {
                            'f1_macro': results['f1_macro'],
                            'model_name': sbert_path,
                            'model_short_name': sbert_name,
                            'texts': texts,
                            'labels': y,
                            'classifier': clf_name
                        }
                except Exception as e:
                    print(f"ERROR: {e}")
                    
        except Exception as e:
            print(f"[ERROR] Failed to process {sbert_name}: {e}")
    
    return all_results, best_sbert_result


def main():
    """Main entry point."""
    print("="*70)
    print("CSE431 NLP Final Project - Level 2 (Roof/Meta) Model")
    print("="*70)
    print("\nRequirements from Project 2.txt:")
    print("  - Word Embedding: Mean of Word2Vec + TF-IDF weighting (Project 1)")
    print("  - Sentence Embedding: SBERT (2 original + 2 multilingual)")
    print("  - Fine-tune best SBERT model")
    print("  - Classifiers: 1 MLP + 3 traditional ML (DT, RF, KNN)")
    print("  - Metrics: Precision, Recall, F1-Score")
    print("="*70)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    best_sbert_overall = {'f1_macro': 0}
    
    # Process Turkish
    tr_logs_dir = PREDICTION_LOGS_DIR / "TR"
    if tr_logs_dir.exists():
        tr_results, tr_best_sbert = process_language(
            "TR", tr_logs_dir, run_dir / "TR",
            word2vec_path=WORD2VEC_MODEL_PATH
        )
        all_results.extend(tr_results)
        if tr_best_sbert and tr_best_sbert['f1_macro'] > best_sbert_overall['f1_macro']:
            best_sbert_overall = tr_best_sbert
            best_sbert_overall['language'] = 'TR'
    
    # Process English
    en_logs_dir = PREDICTION_LOGS_DIR / "EN"
    if en_logs_dir.exists():
        en_results, en_best_sbert = process_language(
            "EN", en_logs_dir, run_dir / "EN",
            word2vec_path=None  # Word2Vec from Project 1 is Turkish only
        )
        all_results.extend(en_results)
        if en_best_sbert and en_best_sbert['f1_macro'] > best_sbert_overall['f1_macro']:
            best_sbert_overall = en_best_sbert
            best_sbert_overall['language'] = 'EN'
    
    # =========================================================================
    # SBERT Fine-tuning (as required by Project 2.txt)
    # =========================================================================
    if best_sbert_overall.get('model_name'):
        print(f"\n{'='*70}")
        print("SBERT FINE-TUNING")
        print(f"{'='*70}")
        print(f"Best pre-trained SBERT: {best_sbert_overall['model_short_name']}")
        print(f"Best F1 before fine-tuning: {best_sbert_overall['f1_macro']:.4f}")
        
        # Load label map for fine-tuning
        if best_sbert_overall['language'] == 'TR':
            ft_label_map = load_command_map(COMMANDS_TR)
            logs_dir = tr_logs_dir
            ft_output_dir = run_dir / "TR" / "sbert_finetuned"
        else:
            ft_label_map = load_command_map(COMMANDS_EN)
            logs_dir = en_logs_dir
            ft_output_dir = run_dir / "EN" / "sbert_finetuned"
        
        ft_output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Fine-tune SBERT
            finetuned_model = fine_tune_sbert(
                best_sbert_overall['model_name'],
                best_sbert_overall['texts'],
                best_sbert_overall['labels'],
                ft_label_map,
                ft_output_dir / "model",
                epochs=3
            )
            
            # Evaluate fine-tuned model
            print(f"\n--- Evaluating Fine-tuned SBERT ---")
            logs = load_prediction_logs(logs_dir)
            
            X_ft, y_ft, _, _ = prepare_dataset(
                logs, ft_label_map, embedding_type='sbert',
                sbert_model=finetuned_model, 
                language=best_sbert_overall['language']
            )
            
            classifiers = get_classifiers()
            for clf_name, clf_info in classifiers.items():
                print(f"  Training {clf_name}...", end=' ')
                try:
                    results, _ = train_and_evaluate(X_ft, y_ft, clf_name, clf_info, ft_output_dir)
                    results['language'] = best_sbert_overall['language']
                    results['embedding'] = f'SBERT-{best_sbert_overall["model_short_name"]}-finetuned'
                    all_results.append(results)
                    print(f"F1={results['f1_macro']:.4f}")
                except Exception as e:
                    print(f"ERROR: {e}")
                    
        except Exception as e:
            print(f"[ERROR] SBERT fine-tuning failed: {e}")
    
    # =========================================================================
    # Results Summary
    # =========================================================================
    if all_results:
        df = pd.DataFrame(all_results)
        
        # Reorder columns
        cols = ['language', 'embedding', 'classifier', 'accuracy', 'precision', 
                'recall', 'f1_macro', 'cv_best_score']
        df = df[[c for c in cols if c in df.columns]]
        
        # Sort by F1 score
        df = df.sort_values('f1_macro', ascending=False)
        
        # Save results
        df.to_csv(run_dir / "results_summary.csv", index=False)
        df.to_excel(run_dir / "results_summary.xlsx", index=False)
        
        print(f"\n{'='*70}")
        print("RESULTS SUMMARY")
        print(f"{'='*70}")
        
        # Format for display
        display_df = df.copy()
        for col in ['accuracy', 'precision', 'recall', 'f1_macro', 'cv_best_score']:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
        
        print(display_df.to_string(index=False))
        
        # Find best model
        best_idx = df['f1_macro'].idxmax()
        best = df.loc[best_idx]
        
        print(f"\n{'='*70}")
        print("BEST MODEL")
        print(f"{'='*70}")
        print(f"Language: {best['language']}")
        print(f"Embedding: {best['embedding']}")
        print(f"Classifier: {best['classifier']}")
        print(f"F1-Score (Macro): {best['f1_macro']:.4f}")
        print(f"Accuracy: {best['accuracy']:.4f}")
        print(f"Precision: {best['precision']:.4f}")
        print(f"Recall: {best['recall']:.4f}")
        
        # Save best model info
        with open(run_dir / "best_model_info.txt", 'w') as f:
            f.write(f"Best Model Summary\n")
            f.write(f"{'='*50}\n")
            f.write(f"Language: {best['language']}\n")
            f.write(f"Embedding: {best['embedding']}\n")
            f.write(f"Classifier: {best['classifier']}\n")
            f.write(f"F1-Score (Macro): {best['f1_macro']:.4f}\n")
            f.write(f"Accuracy: {best['accuracy']:.4f}\n")
            f.write(f"Precision: {best['precision']:.4f}\n")
            f.write(f"Recall: {best['recall']:.4f}\n")
    
    print(f"\n{'='*70}")
    print("STEP 5 COMPLETE - NLP ROOF MODEL")
    print(f"{'='*70}")
    print(f"Results saved to: {run_dir}")
    print(f"\nCompleted evaluations:")
    print(f"  - Word Embedding: Word2Vec+TF-IDF (Project 1) + TF-IDF fallback")
    print(f"  - Sentence Embedding: 2 original + 2 multilingual SBERT models")
    print(f"  - Fine-tuned SBERT: Best performing model")
    print(f"  - Classifiers: MLP, DecisionTree, RandomForest, KNN")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
