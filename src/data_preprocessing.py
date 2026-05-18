import pandas as pd

# Load dataset
df = pd.read_csv("dataset/spotify_dataset.csv")

# Show first 5 rows
print(df.head())

# Show dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

# Remove duplicate rows
df = df.drop_duplicates()

# Show final shape
print("Final Shape:", df.shape)

print("Data preprocessing completed successfully")
# Combine important features
df['combined_features'] = (
    df['artists'].astype(str) + " " +
    df['track_genre'].astype(str)
)

# Show combined features
print(df[['track_name', 'combined_features']].head())
tamil_artists = df[
    df['artists'].str.contains(
        'Anirudh|A.R. Rahman|Yuvan|Sid Sriram',
        case=False,
        na=False
    )
]

# Display Tamil songs
print(tamil_artists[['track_name', 'artists']].head(20))