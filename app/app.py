import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset/spotify_dataset.csv")

# Reduce dataset size
df = df.head(5000)

# Fill missing values
df = df.fillna('')

# Combine features
df['combined_features'] = (
    df['artists'].astype(str) + " " +
    df['track_genre'].astype(str) + " " +
    df['popularity'].astype(str) + " " +
    df['danceability'].astype(str) + " " +
    df['energy'].astype(str)
)

# Vectorization
cv = CountVectorizer()

count_matrix = cv.fit_transform(df['combined_features'])

# Similarity matrix
similarity = cosine_similarity(count_matrix)

# Recommendation function
def recommend(song_name):

    if song_name not in df['track_name'].values:
        return ["Song not found"]

    song_index = df[df['track_name'] == song_name].index[0]

    similar_songs = list(enumerate(similarity[song_index]))

    sorted_songs = sorted(
        similar_songs,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for song in sorted_songs[1:6]:
        recommendations.append(df.iloc[song[0]]['track_name'])

    return recommendations

# Streamlit UI
st.title("Music Recommendation System")

song_name = st.selectbox(
    "Select a song",
    df['track_name'].values
)

if st.button("Recommend"):

    recommendations = recommend(song_name)

    st.write("Recommended Songs:")

    for i, song in enumerate(recommendations, start=1):
     st.success(f"{i}. {song}")