import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


def generate_movie_clusters():
    print("Step 1: Loading your local 'movies_metadata.csv' file...")

    try:
        # read_csv with low_memory=False prevents warnings on large datasets
        df = pd.read_csv('movies_metadata.csv', low_memory=False)
    except FileNotFoundError:
        print("❌ Error: 'movies_metadata.csv' not found in your project folder!")
        print("Please move the file from your Downloads folder into your PyCharm project directory.")
        return

    # Look at your specific dataset's column names:
    # 'title' contains the movie names, 'overview' contains the plot text
    # 'vote_average' contains the ratings
    df = df[['title', 'overview', 'vote_average']].dropna()

    # Standardize column names to keep things simple for the app
    df = df.rename(columns={'title': 'Title', 'overview': 'Description', 'vote_average': 'IMDB_Rating'})

    # This dataset has 45,000+ rows. Let's cluster the top 1,000 movies so it runs quickly.
    df = df.head(1000).copy()

    print("Step 2: Vectorizing descriptions & training K-Means model...")
    # TF-IDF converts the plot text into unique frequency numbers while ignoring stop words
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf_matrix = vectorizer.fit_transform(df['Description'])

    # Set the algorithm to organize movies into 5 distinct clusters
    num_clusters = 5
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(tfidf_matrix)

    print("Step 3: Saving results to disk...")
    # Export the processed data into the file your web app expects
    df.to_csv('clustered_movies.csv', index=False)
    print("📊 Success! 'clustered_movies.csv' generated using your local Kaggle data.")


if __name__ == "__main__":
    generate_movie_clusters()