# Financial News Sentiment Classifier

A multiclass NLP project that classifies financial news sentences as
negative, neutral or positive, deployed as a Streamlit web app.

**Live app:** (https://financial-sentiment-nlp-fg67d4qy2axwvkk4jw7vmk.streamlit.app/)

## Dataset
- Name: Sentiment Analysis for Financial News (Financial PhraseBank)
- Source: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
- Input column: `text`
- Target column: `sentiment` (negative, neutral, positive)
- Size: 4,764 samples after removing duplicates
  (neutral 2,838, positive 1,335, negative 591)

## Preprocessing
Lowercasing, removal of URLs/HTML/numbers/punctuation, stopword removal
(keeping negations such as "not" and "no"), and lemmatization.
Duplicates were removed before and after cleaning.

## Method
- Text representation: TF-IDF (unigrams and bigrams)
- Split: stratified 80/20; vectorizer fitted on training data only
- Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM

## Results
| Model | Accuracy | Macro F1 | Macro Recall |
|---|---|---|---|
| Linear SVM | 0.753 | 0.709 | 0.695 |
| Logistic Regression | 0.744 | 0.702 | 0.711 |
| Naive Bayes | 0.697 | 0.524 | 0.501 |

Selected model: **Logistic Regression**. Its macro F1 is almost the same as
the SVM's, it has the highest macro recall, and it provides probabilities
for the app. Macro F1 was used because the data is imbalanced.

![Confusion matrices](confusion_matrices.png)

## Files
- `notebook.ipynb`: training and evaluation
- `app.py`: Streamlit app
- `model.pkl`, `vectorizer.pkl`: trained model and TF-IDF vectorizer
- `requirements.txt`: dependencies

## Run locally
pip install -r requirements.txt
streamlit run app.py
