import streamlit as st
import os
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')
from nltk.corpus import stopwords

df = pd.read_csv(
    r"C:\Users\Karthika\Documents\Project\Client_Project\imdb\imdb_movies_2024.csv"
)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    stop_words = set(stopwords.words("english"))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df["clean_storyline"] = df["Storyline"].apply(clean_text)


vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["clean_storyline"])


def recommend_movies(user_storyline, top_n=5):
    user_storyline = clean_text(user_storyline)
    user_vector = vectorizer.transform([user_storyline])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)[0]
    top_indices = similarity_scores.argsort()[::-1][:top_n]
    return df.iloc[top_indices][["Title", "Storyline"]]
  


st.set_page_config(page_title="Movie Recommendation System", layout="wide")

st.title("🎬 IMDb 2024 MOVIE RECOMMENDATION SYSTEM")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://www.bing.com/th/id/OIP.RKCXVyVICTnybD4hRDDNJAHaHa?w=189&h=211&c=8&rs=1&qlt=90&o=6&cb=defcache1&dpr=1.3&pid=3.1&rm=2&defcache=1");
    background-size: cover;
    background-position: center;
}
</style>
""", unsafe_allow_html=True)



st.write("Enter a movie storyline to get similar movie recommendations.")

user_input = st.text_area("Enter Movie Storyline")

if st.button("Recommend Movies"):
    if user_input.strip() == "":
        st.warning("Please enter a storyline.")
    else:
        recommendations = recommend_movies(user_input)
        st.subheader("Top 5 Recommended Movies")

        for index, row in recommendations.iterrows():
            st.markdown(f"### 🎥 {row['Title']}")
            st.write(row["Storyline"])
            st.markdown("---")
