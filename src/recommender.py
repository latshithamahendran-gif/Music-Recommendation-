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

# Convert text into vectors
cv = CountVectorizer()

count_matrix = cv.fit_transform(df['combined_features'])

# Calculate similarity
similarity = cosine_similarity(count_matrix)

# Recommendation function
def recommend(song_name):

    # Check if song exists
    if song_name not in df['track_name'].values:
        print("Song not found")
        return

    # Get song index
    song_index = df[df['track_name'] == song_name].index[0]

    # Get similarity scores
    similar_songs = list(enumerate(similarity[song_index]))

    # Sort songs based on similarity
    sorted_songs = sorted(
        similar_songs,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRecommended Songs:\n")

    # Print top 5 recommendations
    for song in sorted_songs[1:6]:
        print(df.iloc[song[0]]['track_name'])

# Test recommendation
recommend("Comedy")