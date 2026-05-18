import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset/spotify_dataset.csv")
df = df.head(5000)

# Fill missing values
df = df.fillna('')

# Combine features
df['combined_features'] = (
    df['artists'].astype(str) + " " +
    df['track_genre'].astype(str)
)

# Convert text into numerical vectors
cv = CountVectorizer()

count_matrix = cv.fit_transform(df['combined_features'])

# Calculate cosine similarity
similarity = cosine_similarity(count_matrix)

# Print similarity matrix shape
print(similarity.shape)

print("Model created successfully")