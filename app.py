"""
Streamlit web app: News Article Category Classifier
Run locally:  streamlit run app.py
"""
import re
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="News Category Classifier", page_icon="📰", layout="centered")

# ---------------------------------------------------------------
# Load resources once (cached, so the app stays fast between clicks)
# ---------------------------------------------------------------
@st.cache_resource
def load_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    model = joblib.load("models/best_model.joblib")
    vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
    return model, vectorizer, set(stopwords.words("english")), WordNetLemmatizer()

model, vectorizer, STOP_WORDS, lemmatizer = load_resources()

# ---------------------------------------------------------------
# Cleaning function -- MUST be identical to the one used in training
# (Step 2), otherwise the model sees text it was never trained on.
# ---------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [
        lemmatizer.lemmatize(t)
        for t in text.split()
        if t not in STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)

# ---------------------------------------------------------------
# User interface
# ---------------------------------------------------------------
st.title("News Article Category Classifier")
st.write(
    "Paste a news headline or article below and the model will predict which "
    f"of its **{len(model.classes_)} categories** it belongs to."
)

EXAMPLES = {
    "Sports": "The striker scored twice in the second half as the team won the league title for the first time in a decade.",
    "Tech": "The company unveiled a new smartphone powered by its latest chip, with improved battery life and an upgraded camera.",
    "Politics": "Republican senators blocked the Democratic bill on Wednesday, with the Senate majority leader accusing the president of ignoring Congress and voters.",
}
choice = st.selectbox("Try an example (optional)", ["-"] + list(EXAMPLES))
default_text = EXAMPLES.get(choice, "")

user_text = st.text_area("Enter text", value=default_text, height=220,
                         placeholder="Paste a headline or article here...")

if st.button("Predict category", type="primary"):
    if len(user_text.split()) < 5:
        st.warning("Please enter at least a few words so the model has something to work with.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("No usable words were found after cleaning. Try different text.")
        else:
            features = vectorizer.transform([cleaned])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
            else:  # e.g. LinearSVC: turn decision scores into probabilities (softmax)
                scores = model.decision_function(features)[0]
                probs = np.exp(scores - scores.max()); probs = probs / probs.sum()
            prob_df = (pd.DataFrame({"Category": model.classes_, "Probability": probs})
                       .sort_values("Probability", ascending=False)
                       .reset_index(drop=True))

            top = prob_df.iloc[0]
            st.subheader(f"Predicted category: {top['Category']}")
            st.metric("Confidence", f"{top['Probability'] * 100:.1f}%")

            if top["Probability"] < 0.40:
                st.info("The model is not very sure about this one. The text may "
                        "overlap several categories.")

            st.markdown("**Top 5 categories**")
            st.bar_chart(prob_df.head(5).set_index("Category"), color="#333333")

            with st.expander("See all category probabilities"):
                show = prob_df.copy()
                show["Probability"] = (show["Probability"] * 100).round(2).astype(str) + " %"
                st.dataframe(show, hide_index=True, width="stretch")

st.caption("Model: TF-IDF + Logistic Regression, trained on a news-article dataset.")
