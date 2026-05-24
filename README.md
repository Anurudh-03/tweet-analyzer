# Twitter Sentiment Analysis Model

This project implements a Natural Language Processing (NLP) model to classify the sentiment of tweets as either **Positive** or **Negative**. It utilizes a Logistic Regression classifier trained on vectorized text data.

## Project Overview

The model processes raw Twitter data through a series of preprocessing steps and converts it into a numerical format that a machine learning algorithm can understand.

### Key Features
* **Preprocessing:** Includes removal of special characters, conversion to lowercase, and stopword removal using NLTK.
* **Stemming:** Uses the `PorterStemmer` to reduce words to their root form (e.g., "happily" becomes "happi").
* **Vectorization:** Implements `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) to convert text into numerical features.
* **Classification:** Employs **Logistic Regression** for binary sentiment classification.

## Tech Stack
* **Language:** Python
* **Libraries:** * `pandas` & `numpy` (Data manipulation)
    * `re` (Regular expressions for text cleaning)
    * `nltk` (Natural Language Toolkit for NLP tasks)
    * `scikit-learn` (Machine learning model and vectorization)
    * `pickle` (Model serialization)

## Workflow

1.  **Data Loading:** The model is trained on a dataset containing 1.6 million tweets.
2.  **Text Preprocessing:**
    * Non-alphabetic characters are removed.
    * All text is converted to lowercase.
    * The text is split into individual words.
    * Stopwords (common words like "the", "a", etc.) are removed, and the remaining words are stemmed.
3.  **Feature Extraction:** The `TfidfVectorizer` converts the cleaned text into numerical vectors.
4.  **Model Training:** The data is split into training and testing sets (80/20 split), and the Logistic Regression model is trained on the training features.
5.  **Evaluation:** The model's performance is measured using `accuracy_score`.
6.  **Saving the Model:** The trained model and the vectorizer are saved as `.sav` files for future deployment.

## Repository Files

* `twitter.ipynb`: The primary Jupyter Notebook containing the full training pipeline.
* `trained_model.sav`: The serialized Logistic Regression model.
* `vectorizer.sav`: The serialized TF-IDF vectorizer (required for transforming new input text).

## How to Use

### 1. Prerequisites
Ensure you have the required libraries installed:
```bash
pip install numpy pandas nltk scikit-learn
```

### 2. Loading the Model and Vectorizer
To use the model in a new script or UI, load the saved `.sav` files:

```python
import pickle

# Load the model
loaded_model = pickle.load(open('trained_model.sav', 'rb'))

# Load the vectorizer
vectorizer = pickle.load(open('vectorizer.sav', 'rb'))
```

### 3. Making a Prediction
Before predicting, the new input must go through the same preprocessing (stemming) used during training:

```python
# 1. Stem the input text
processed_text = stemming("I am so happy with this result!")

# 2. Transform text to numerical features
features = vectorizer.transform([processed_text])

# 3. Predict
prediction = loaded_model.predict(features)

if prediction[0] == 1:
    print("Positive Sentiment")
else:
    print("Negative Sentiment")
```

## Future Enhancements
* Implementation of a real-time UI using **Streamlit**.
* Integration of a batch-processing feature for CSV uploads.
* Experimenting with Deep Learning models (like LSTMs or Transformers) to compare accuracy.