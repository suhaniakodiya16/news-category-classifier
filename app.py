import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.title("📰 News Category Classifier")
st.write("Enter a news headline or text below to predict its category!")

# Load data and train model quickly for the app
df = pd.read_csv('bbc_news_data.csv')
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_tfidf = vectorizer.fit_transform(df['text'])
model = LogisticRegression()
model.fit(X_tfidf, df['category'])

# User input box
user_input = st.text_area("News Text:", "Apple announces a new revolutionary chip.")

if st.button("Predict Category"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]
        st.success(f"Predicted Category: **{prediction.upper()}**")