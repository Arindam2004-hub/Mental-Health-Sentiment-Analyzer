import numpy as np
import os
import re
import pickle
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# load all models once
def load_all_models():
    keras_model = load_model(os.path.join(BASE_DIR, 'model', 'sentiment_model.h5'))
    w2v_model   = Word2Vec.load(os.path.join(BASE_DIR, 'model', 'word2vec_model.bin'))

    with open(os.path.join(BASE_DIR, 'model', 'label_encoder.pkl'), 'rb') as f:
        le = pickle.load(f)

    return keras_model, w2v_model, le


# text cleaning
def clean_text(text):
    sw_list = set(stopwords.words('english'))

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    # remove stopwords but keep negations
    keep_words = {"not", "no", "never", "nor", "neither", "dont", "cant", "wont"}
    sw_list = sw_list - keep_words

    text = " ".join([word for word in text.split() if word not in sw_list])
    return text


# doc to vector
def doc_vector(doc, w2v_model):
    words = [word for word in doc.split() if word in w2v_model.wv.index_to_key]

    if len(words) == 0:
        return np.zeros(w2v_model.vector_size)

    return np.mean(w2v_model.wv[words], axis=0)


# predict
def predict_sentiment(text, keras_model, w2v_model, le):
    cleaned    = clean_text(text)
    vector     = doc_vector(cleaned, w2v_model)
    vector     = vector.reshape(1, -1)
    pred_prob  = keras_model.predict(vector, verbose=0)
    pred_class = np.argmax(pred_prob, axis=1)[0]
    confidence = float(np.max(pred_prob))
    label      = le.inverse_transform([pred_class])[0]

    all_probs = {
        le.inverse_transform([i])[0]: float(pred_prob[0][i])
        for i in range(len(pred_prob[0]))
    }

    return label, confidence, all_probs