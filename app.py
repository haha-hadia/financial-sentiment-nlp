import re
import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english")) - {"no", "not", "nor", "against", "down", "up"}
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(tokens)

@st.cache_resource
def load_artifacts():
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")

model, vectorizer = load_artifacts()

st.set_page_config(page_title="Financial News Sentiment", page_icon="📈")
st.title("📈 Financial News Sentiment Classifier")
st.write("Paste a financial news sentence and the model will classify it as "
         "**negative**, **neutral** or **positive**.")

text = st.text_area("Enter financial news text:", height=150,
                    placeholder="e.g. Operating profit rose to EUR 13.1 mn from EUR 8.7 mn a year earlier.")

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        clean = preprocess_text(text)
        if not clean:
            st.warning("No usable words found after cleaning. Try a longer sentence.")
        else:
            vec = vectorizer.transform([clean])
            pred = model.predict(vec)[0]
            probs = model.predict_proba(vec)[0]

            icons = {"negative": "🔴", "neutral": "⚪", "positive": "🟢"}
            st.subheader(f"Prediction: {icons.get(pred, '')} {pred.upper()}")
            st.write(f"Confidence: **{probs.max():.1%}**")

            prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs}).set_index("Class")
            st.bar_chart(prob_df)
            st.dataframe(prob_df.style.format("{:.1%}"))

st.caption("Model: TF-IDF + Logistic Regression, trained on the Financial PhraseBank dataset.")
