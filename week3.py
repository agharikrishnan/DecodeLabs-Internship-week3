import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


print("--- [INPUT PHASE] ---")

data = {
    'Movie_Title': [
        'The Matrix', 
        'Inception', 
        'Interstellar', 
        'The Conjuring', 
        'Insidious', 
        'The Hangover', 
        'Superbad'
    ],
    'Genres_Tags': [
        'Sci-Fi Action Cyberpunk Philosophical',
        'Sci-Fi Thriller Dreams Mind-Bending',
        'Sci-Fi Drama Space Exploration Time-Travel',
        'Horror Supernatural Paranormal Ghost',
        'Horror Supernatural Haunted Demon Thriller',
        'Comedy Humor Raunchy Friendship Vegas',
        'Comedy Humor Teen Coming-Of-Age Friendship'
    ]
}

df = pd.DataFrame(data)
print(f"Dataset compiled successfully. Total movies cataloged: {len(df)}")
print("Movie database preview:\n", df[['Movie_Title', 'Genres_Tags']], "\n")

user_input = input("Enter a movie you like from the list to get recommendations: ").strip()

df['Title_Lower'] = df['Movie_Title'].str.lower()

if user_input.lower() not in df['Title_Lower'].values:
    print(f"\n[ERROR] '{user_input}' not found in database. Please check spelling and try again.")
    exit()

target_idx = df[df['Title_Lower'] == user_input.lower()].index[0]
target_title = df.loc[target_idx, 'Movie_Title']
print(f"Target Anchor Selected: {target_title}\n")



print("--- [PROCESS PHASE] ---")

vectorizer = CountVectorizer()
vector_matrix = vectorizer.fit_transform(df['Genres_Tags'])

print(f"Vector Space Matrix dimension size: {vector_matrix.shape}")
print("Extracted Vocabulary Map features:\n", vectorizer.get_feature_names_out(), "\n")

similarity_scores = cosine_similarity(vector_matrix)
print("Structural Similarity Matrix computed successfully.\n")


print("--- [OUTPUT PHASE] ---")

movie_similarities = list(enumerate(similarity_scores[target_idx]))


sorted_recommendations = sorted(movie_similarities, key=lambda x: x[1], reverse=True)

print(f"### TOP RECOMMENDATIONS FOR '{target_title}' ###\n")
count = 1

for idx, score in sorted_recommendations:
    if idx == target_idx:
        continue  # Skip self matching
        
    recommended_title = df.loc[idx, 'Movie_Title']
    recommended_genres = df.loc[idx, 'Genres_Tags']
    
    print(f"{count}. {recommended_title}")
    print(f"   Similarity Score: {score:.4f}")
    print(f"   Matching Framework Attributes: {recommended_genres}\n")
    
    count += 1
    if count > 3:  # Terminate after showing top 3 most relevant items
        break