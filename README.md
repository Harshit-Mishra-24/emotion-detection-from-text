# Emotion Detection from Text

A machine learning project that detects the **emotion in a piece of text**. It classifies text into six emotions: **sadness, joy, love, anger, fear and surprise**, and comes with a **Streamlit** web app that shows the predicted emotion and a confidence score for each emotion.

## Results

Trained on 16,000 labelled sentences and tested on a 20% hold-out split (`random_state=42`):

| Model | Features | Test accuracy |
| --- | --- | --- |
| **Logistic Regression** | **TF-IDF** | **86.3%** |
| Multinomial Naive Bayes | Bag-of-Words | 76.8% |
| Multinomial Naive Bayes | TF-IDF | 66.1% |

Logistic Regression with TF-IDF performed best and is the model used in the app.

## Dataset

`train.txt` has 16,000 short English sentences, each labelled with one emotion (format: `text;emotion`).

| Emotion | Sentences |
| --- | --- |
| Joy | 5,362 |
| Sadness | 4,666 |
| Anger | 2,159 |
| Fear | 1,937 |
| Love | 1,304 |
| Surprise | 572 |

The classes are imbalanced, so surprise and love are harder to predict than joy and sadness.

## Method

1. **Cleaning**: lowercase, remove punctuation, numbers, emojis and English stop words (NLTK).
2. **Features**: Bag-of-Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`).
3. **Models**: Multinomial Naive Bayes and Logistic Regression, compared by accuracy.
4. **Saving**: the best model and the TF-IDF vectorizer are saved with `pickle`.

## Web app

`emotionapp.py` is a Streamlit app. Type a sentence, click **Detect Emotion**, and it shows the predicted emotion with a confidence bar for every emotion.

## Project structure

```
finalproject.ipynb      data cleaning, feature extraction, model comparison
emotionapp.py           Streamlit web app
emotion_model.pkl       trained Logistic Regression model
tfidf_vectorizer.pkl    fitted TF-IDF vectorizer
train.txt               labelled dataset
requirements.txt        Python dependencies
```

## How to run

```bash
git clone https://github.com/Harshit-Mishra-24/emotion-detection-from-text.git
cd emotion-detection-from-text
pip install -r requirements.txt
streamlit run emotionapp.py
```

The saved model was trained with scikit-learn 1.8.0, so `requirements.txt` pins that version.

## Tech stack

Python, scikit-learn, NLTK, Pandas, NumPy, Matplotlib, Seaborn, Streamlit

## Limitations and future work

- Works on short English sentences, and it can't understand sarcasm or mixed emotions.
- Accuracy is lower for the rare classes (surprise, love). Class balancing or a transformer model such as BERT could help.
