# Smart Home Voice Command Recognition (NLP)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-blue)
![SBERT](https://img.shields.io/badge/SBERT-Sentence--Transformers-orange)
![Course](https://img.shields.io/badge/Course-CSE431-lightgrey)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

---

## 📖 Overview

This repository contains two progressive Natural Language Processing projects developed for the **CSE 431 - Natural Language Processing with Machine Learning** course, focused on **Smart Home Voice Command Recognition**.

1. **Project 1 (`cse431_hw01_211805056_221805088/`):** **Turkish Smart Home Command Recognition System** — Builds a custom Turkish smart home command corpus (**42 target commands**, **259 variations**, **218 phrase tokens**) and fine-tunes a pre-trained Turkish Word2Vec model (`412,457` words, `400` dimensions from [akoksal/Turkish-Word2Vec](https://github.com/akoksal/Turkish-Word2Vec)). Evaluates four vectorization strategies (`Word2Vec + Mean`, `Word2Vec + TF-IDF`, `Phrase Word2Vec + Mean`, and `Phrase Word2Vec + TF-IDF`) using Cosine Similarity matching (threshold `0.5`).
2. **Project 2 (`cse431_hw02_211805056_221805088_ 211805038_211805050/`):** **Bilingual (TR & EN) Two-Level Voice Command Recognition System** — Extends Project 1 into a full two-level machine learning pipeline across **Turkish (66 classes, 2,344 segments)** and **English (69 classes, 2,417 segments)** (`4,761` total audio segments at `16 kHz`, `1.0s` window). Combines **Level 1** acoustic signal processing with **Level 2** NLP meta-classification (`X = [Text Embedding | Confidence Features]`), comparing `Word2Vec + TF-IDF`, `TF-IDF`, four `SBERT` models, domain-specific `SBERT` fine-tuning, and four classifiers (`MLP`, `Random Forest`, `Decision Tree`, `KNN`) tuned via 3-fold `GridSearchCV`.

---

## 🏗️ System Architecture (Project 2)

```mermaid
flowchart LR
    Audio["Raw Audio Input (16 kHz)"] --> L1Prep["Bandpass Filter (100-6000 Hz) & 20-Band Mel Spectrogram"]
    L1Prep --> L1Win["Sliding Window (1.0s window, 0.1s hop) + RandomForest (Level 1)"]
    L1Win --> TextOut["Predicted Command Texts"]
    L1Win --> ConfOut["Confidence Score Logs"]
    TextOut --> Embed["Text Embeddings (Word2Vec+TF-IDF / TF-IDF / SBERT / Fine-tuned SBERT)"]
    ConfOut --> ConfFeat["8 Confidence Features (non_silence, mean/max/std, top_ratio, transitions, entropy)"]
    Embed --> Concat["Feature Vector X = [Text Embedding | Confidence Features]"]
    ConfFeat --> Concat
    Concat --> Clf["Level 2 Classifier (MLP / RandomForest / DecisionTree / KNN)"]
    Clf --> Final["Final Smart Home Command Prediction"]
```

---

## 🛠️ Methodology

### Project 1 — Word2Vec & Phrase Embeddings (Turkish)
* **Corpus:** 42 canonical target commands across categories including lighting control, brightness adjustment, color changes, climate control, temperature queries, fan control, TV/multimedia, blinds/curtains, alarms, confirmations, and scene modes (`259` total variations, `218` forced multi-word phrase tokens such as `ışığı_aç`).
* **Base Model:** Pre-trained Turkish Word2Vec (`412,457` words, `400` dimensions) fine-tuned on the command corpus using Gensim.
* **Vectorization Methods:**
  1. `Word2Vec + Mean`: Arithmetic mean of word embeddings.
  2. `Word2Vec + TF-IDF`: TF-IDF weighted mean of word embeddings.
  3. `Phrase Word2Vec + Mean`: Multi-word phrase tokens with mean pooling.
  4. `Phrase Word2Vec + TF-IDF`: Multi-word phrase tokens with TF-IDF weighting.
* **Evaluation Dataset:** Balanced test set of **41 correct command variations** and **20 incorrect / out-of-set phrases** evaluated with Cosine Similarity (`threshold = 0.5`).

### Project 2 — Two-Level Pipeline & SBERT Meta-Classification (TR & EN)
* **Level 1 (Signal Processing):** Bandpass filtering (`100–6000 Hz`), `20`-band Mel spectrogram feature extraction, sliding window analysis (`1.0s` window, `0.1s` hop), and a windowed `RandomForest` classifier.
* **Level 2 Text Embeddings:**
  * **Word Embeddings:** `Word2Vec + TF-IDF` weighted mean (`400` dims, Turkish only) and `TF-IDF` vectorization.
  * **Sentence Embeddings (SBERT):** `all-MiniLM-L6-v2` (`384` dims), `all-mpnet-base-v2` (`768` dims), `paraphrase-multilingual-MiniLM-L12-v2` (`384` dims), and `distiluse-base-multilingual-cased-v2` (`512` dims).
  * **SBERT Fine-Tuning:** Best base model (`distiluse-base-multilingual-cased-v2`) fine-tuned on `484` command pairs for `3` epochs using `CosineSimilarityLoss`.
* **Confidence Features (8 features):** `non_silence_count`, `non_silence_ratio`, `mean`, `max`, `std` of non-silence confidence scores, `top_command_ratio`, `transition_count`, and prediction `entropy`.
* **Classifiers (3-fold `GridSearchCV`):** `MLP` (hidden layers `[(100,), (100, 50), (100, 50, 25)]`), `Decision Tree` (`max_depth`: 5–20), `Random Forest` (`100–200` estimators), and `K-Nearest Neighbors` (`k`: 3–11).

---

## 📈 Results & Performance

### Project 1: Turkish Command Recognition (Threshold = 0.5)

| Method | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Word2Vec + Mean** | 0.7500 | 0.7317 | **0.7407** |
| **Word2Vec + TF-IDF** | 0.7143 | 0.7317 | 0.7229 |
| **Phrase Word2Vec + Mean** | **0.9130** | 0.5122 | 0.6562 |
| **Phrase Word2Vec + TF-IDF** | **0.9130** | 0.5122 | 0.6562 |

> **Key Insight & Limitation:** Phrase-based Word2Vec achieved **91.30% precision**, minimizing false command executions in smart home control, while `Word2Vec + Mean` achieved the highest F1-score (`0.7407`). A notable limitation of distributional semantics is that antonym pairs such as `"aç"` (turn on) and `"kapat"` (turn off) share similar linguistic contexts and can occasionally be confused.

### Project 2: Turkish (TR) Results

| Embedding | Classifier | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **TF-IDF** | RandomForest | **0.9717** | **0.9723** | **0.9710** |
| **TF-IDF** | MLP | 0.9670 | 0.9659 | 0.9647 |
| **TF-IDF** | DecisionTree | 0.9540 | 0.9531 | 0.9520 |
| **TF-IDF** | KNN | 0.9490 | 0.9451 | 0.9439 |
| **Word2Vec + TF-IDF** | MLP | 0.9312 | 0.9296 | 0.9267 |
| **Word2Vec + TF-IDF** | RandomForest | 0.9227 | 0.9128 | 0.9089 |
| **SBERT (`distiluse-multilingual`)** | MLP | 0.9169 | 0.9091 | 0.9078 |
| **SBERT (`paraphrase-multilingual`)** | MLP | 0.9088 | 0.9043 | 0.9025 |
| **Word2Vec + TF-IDF** | KNN | 0.8758 | 0.8686 | 0.8649 |
| **Word2Vec + TF-IDF** | DecisionTree | 0.7681 | 0.7340 | 0.7356 |

### Project 2: English (EN) Results

| Embedding | Classifier | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **SBERT (Fine-Tuned)** | RandomForest | 0.9775 | **0.9752** | **0.9747** |
| **TF-IDF** | KNN | **0.9778** | 0.9731 | 0.9735 |
| **TF-IDF** | RandomForest | 0.9756 | 0.9731 | 0.9723 |
| **SBERT (Fine-Tuned)** | MLP | 0.9743 | 0.9710 | 0.9704 |
| **TF-IDF** | MLP | 0.9726 | 0.9710 | 0.9697 |
| **SBERT (Fine-Tuned)** | KNN | 0.9718 | 0.9689 | 0.9678 |
| **TF-IDF** | DecisionTree | 0.9703 | 0.9669 | 0.9666 |
| **SBERT (`distiluse-multilingual`)** | MLP | 0.9546 | 0.9503 | 0.9503 |
| **SBERT (`paraphrase-multilingual`)** | MLP | 0.9442 | 0.9400 | 0.9386 |
| **SBERT (`all-MiniLM-L6-v2`)** | MLP | 0.8964 | 0.8861 | 0.8859 |

### Project 2: Best Models Summary

| Rank | Language | Embedding | Classifier | F1-Score |
| :---: | :---: | :--- | :--- | :---: |
| 1 | EN | **SBERT (Fine-Tuned)** | RandomForest | **0.9747** |
| 2 | EN | TF-IDF | KNN | 0.9735 |
| 3 | EN | TF-IDF | RandomForest | 0.9723 |
| 4 | TR | TF-IDF | RandomForest | 0.9710 |
| 5 | EN | SBERT (Fine-Tuned) | MLP | 0.9704 |

> **Key Finding:** Domain-specific fine-tuning of `distiluse-base-multilingual-cased-v2` on 484 command pairs improved its F1-score from **0.9503** to **0.9747** (**+0.0244**), outperforming plain TF-IDF, while `RandomForest` and `MLP` consistently proved to be the most reliable classifiers across all embedding spaces.

---

## 📁 Repository Structure

```text
Smart-Home-Voice-Command-Recognition-NLP/
├── cse431_hw01_211805056_221805088/
│   ├── cse431_hw01_211805056_221805088.ipynb
│   └── NLP_Project#1_Report.pdf
├── cse431_hw02_211805056_221805088_ 211805038_211805050/
│   ├── cse431_hw02_211805056_221805088_ 211805038_211805050.py
│   └── NLP_Project#2_Report.pdf
├── .gitignore
├── LICENSE
└── README.md
```

* **Project 1 Notebook:** [cse431_hw01_211805056_221805088.ipynb](cse431_hw01_211805056_221805088/cse431_hw01_211805056_221805088.ipynb)
* **Project 1 Report:** [NLP_Project#1_Report.pdf](cse431_hw01_211805056_221805088/NLP_Project%231_Report.pdf)
* **Project 2 Pipeline Script:** [cse431_hw02_211805056_221805088_ 211805038_211805050.py](cse431_hw02_211805056_221805088_%20211805038_211805050/cse431_hw02_211805056_221805088_%20211805038_211805050.py)
* **Project 2 Report:** [NLP_Project#2_Report.pdf](cse431_hw02_211805056_221805088_%20211805038_211805050/NLP_Project%232_Report.pdf)

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/nihathk/Smart-Home-Voice-Command-Recognition-NLP.git
cd Smart-Home-Voice-Command-Recognition-NLP
```

### 2. Install Dependencies
```bash
pip install numpy pandas scikit-learn gensim sentence-transformers torch openpyxl joblib tqdm jupyter
```

### 3. External Assets Required to Re-run
* **Project 1:** `TR_Commands.xlsx` and the pre-trained Turkish Word2Vec binary (`trmodel` from [akoksal/Turkish-Word2Vec](https://github.com/akoksal/Turkish-Word2Vec)). Running Project 1 exports `smart_home_word2vec.model` and `smart_home_word2vec_phrases.model`.
* **Project 2:** `TR_Commands.xlsx`, `EN_Commands.xlsx`, `smart_home_word2vec.model`, and Level 1 prediction logs placed under `prediction_logs_v2/TR` and `prediction_logs_v2/EN`.

### 4. Run
```bash
# Project 1
jupyter notebook cse431_hw01_211805056_221805088/cse431_hw01_211805056_221805088.ipynb

# Project 2
python "cse431_hw02_211805056_221805088_ 211805038_211805050/cse431_hw02_211805056_221805088_ 211805038_211805050.py"
```

---

## 👥 Team Members

### Project 1
* **Nursena Duman** (211805056)
* **Nihat Harun Karadana** (221805088) — [@nihathk](https://github.com/nihathk)

### Project 2
* **Nursena Duman** (211805056)
* **Nihat Harun Karadana** (221805088) — [@nihathk](https://github.com/nihathk)
* **Abdullah Emin Şişman** (211805038)
* **Berk Barış Deniz** (211805050)

---

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
