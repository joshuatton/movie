## Joshua Ton
## Movie Recommender using sci-kit learn to recommend movies from the movie_dataset.csv stat sheet based on what movie a user already likes

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
###### helper functions. Use them when needed #######
def get_title_from_index(index):
    return df[df.index == index]["title"].values[0]

def get_index_from_title(title):
    return df[df.title == title]["index"].values[0]
##################################################

##Step 1: Read CSV File
df = pd.read_csv('movie_dataset.csv')

##Step 2: Select Features
features = ['keywords','cast','genres','director']

##Step 3: Create a column in DF which combines all selected features
for feature in features:
    df[feature] = df[feature].fillna('')
# iterates through each column in the dataframe, fills any empty field in the dataframe with empty string

def combine_features(row):
    return row['keywords'] + " " + row['cast'] + " " + row['genres'] + " " + row['director']

df["combined_features"] = df.apply(combine_features,axis=1)
print(df["combined_features"].head())

## Step 4: Create count matrix from this new combined column
cv = CountVectorizer()
count_matrix = cv.fit_transform(df["combined_features"])
print(count_matrix.toarray())

##Step 5: Compute the Cosine Similarity based on the count_matrix
similarity_scores = cosine_similarity(count_matrix)

## Step 6: Get index of this movie from its title
movie_user_likes = "Alien"
mul_index = get_index_from_title(movie_user_likes)

## Step 7: Get a list of similar movies in descending order of similarity score
index_similarity_tuple = list(enumerate(similarity_scores[mul_index]))
sorted_movies = sorted(index_similarity_tuple, key=lambda x: x[1], reverse=True)

## Step 8: Print titles of first 50 movies
i=0
for movie in sorted_movies:
    print(get_title_from_index(movie[0]))
    i += 1
    if i>50:
        break

# project inspired by coderheroku workshop
