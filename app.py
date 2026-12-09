import re

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Steam Game Genre Classifier", page_icon="🎮")


# ---------- Load NLTK data, model and vectorizer (cached) ----------
@st.cache_resource
def load_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer, set(stopwords.words("english")), WordNetLemmatizer()


model, vectorizer, stop_words, lemmatizer = load_resources()


# ---------- Same cleaning steps as the notebook ----------
def clean_text(text):
    text = text.lower()                                # lowercase
    text = re.sub(r"[^a-z\s]", " ", text)              # keep only letters
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words
             if w not in stop_words and len(w) > 2]    # stopwords + lemmatize
    return " ".join(words)


# ---------- User interface ----------
st.title("🎮 Steam Game Genre Classifier")
st.write("Paste a game description and the model predicts its genre "
         "(Action, Adventure, Casual, RPG, Racing, Simulation or Strategy).")

examples = {
    "-- choose an example --": "",
    "Strategy": "Build your own city, manage resources, and defeat rival kingdoms in this turn-based strategy game.",
    "Racing": "Race supercars on 20 tracks, upgrade your engine and tires, and compete in online multiplayer races.",
    "RPG": "Create your hero, level up your skills, collect legendary loot and complete quests in a vast fantasy world.",
}
choice = st.selectbox("Try an example", list(examples.keys()))
user_text = st.text_area("Game description", value=examples[choice], height=200)

if st.button("Predict genre"):
    if len(user_text.split()) < 3:
        st.warning("Please enter a longer description (at least a few words).")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("No usable words were found after cleaning. Try a different description.")
        else:
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]
            probs = model.predict_proba(vector)[0]

            st.success(f"Predicted genre: **{prediction}**  "
                       f"(confidence {probs.max() * 100:.1f}%)")

            prob_df = (pd.DataFrame({"Genre": model.classes_, "Probability": probs})
                       .sort_values("Probability", ascending=False)
                       .set_index("Genre"))
            st.bar_chart(prob_df)
            st.dataframe(prob_df.style.format("{:.1%}"))

st.caption("Model: Logistic Regression + TF-IDF (unigrams and bigrams). "
           "Trained on Steam Games Dataset descriptions.")
