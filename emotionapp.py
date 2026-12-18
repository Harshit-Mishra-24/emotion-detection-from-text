import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords

# Load model
with open("emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

emotion_map = {
    0: "😢 Sadness",
    1: "😊 Joy",
    2: "❤️ Love",
    3: "😡 Anger",
    4: "😨 Fear",
    5: "😲 Surprise"
}

def remove_punc(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    return ''.join(ch for ch in txt if not ch.isdigit())

def remove_emojis(txt):
    return ''.join(ch for ch in txt if ch.isascii())

def remove_stopwords(txt):
    return " ".join(
        [w for w in txt.split() if w not in stop_words]
    )

def preprocess(text):
    text = text.lower()
    text = remove_punc(text)
    text = remove_numbers(text)
    text = remove_emojis(text)
    text = remove_stopwords(text)
    return text

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Emotion Detection System")

text = st.text_area(
    "Enter your text",
    height=200
)

if st.button("Detect Emotion"):

    processed = preprocess(text)

    vector = vectorizer.transform([processed])

    pred = model.predict(vector)[0]

    st.success(
        f"Predicted Emotion: {emotion_map[pred]}"
    )

    if hasattr(model, "predict_proba"):

        probs = model.predict_proba(vector)[0]

        st.subheader("Confidence Scores")

        for i, p in enumerate(probs):

            st.write(
                emotion_map[i],
                f"{round(p*100,2)}%"
            )

            st.progress(float(p))