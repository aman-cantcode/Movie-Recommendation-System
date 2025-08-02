from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import streamlit as st

app = Flask(__name__)
CORS(app)


rating = pd.read_csv('ratings_small.csv')
rating = rating.drop('timestamp', axis=1)

movies = pd.read_csv('movies_metadata.csv', low_memory=False)
movies = movies.drop([19730, 35587, 29503], errors='ignore')
movies_data = movies[['id', 'title']].copy()
movies_data['id'] = pd.to_numeric(movies_data['id'], errors='coerce')
movies_data = movies_data.dropna()
movies_data['id'] = movies_data['id'].astype('int64')
movies_data = movies_data.rename(columns={'id': 'movieId'})


movies_data_merge = pd.merge(rating, movies_data, on='movieId')
user_item_matrix = movies_data_merge.pivot_table(index='userId', columns='title', values='rating', aggfunc='mean')
movie_corr = user_item_matrix.corr(method='pearson', min_periods=5)

@app.route('/movies', methods=['GET'])
def get_movies():
    movie_titles = movies_data_merge['title'].dropna().unique().tolist()
    return jsonify({'movies': sorted(movie_titles)})



def get_recommendations(data):
    recom = pd.Series(dtype=float)
    
    for i in range(len(data)):
        movie = data['Movie'][i]
        rating = data['Rating'][i]
        if movie not in movie_corr:
            continue
        recom_mov = movie_corr[movie].dropna()
        recom_mov = recom_mov.map(lambda x: x * rating)
        recom = pd.concat([recom, recom_mov])
    
    recom = recom.groupby(recom.index).sum()
    recom=pd.DataFrame(recom,columns=["Rating"])
    
    rated_movies = set(data['Movie'])
    recom = recom[~recom.index.isin(rated_movies)]
    
    recom = recom.sort_values(by='Rating', ascending=False)
    return recom.head(10)



@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    user_ratings = data['ratings'] 

    df = pd.DataFrame({
        'Movie': list(user_ratings.keys()),
        'Rating': list(user_ratings.values())
    })

    recommendations = get_recommendations(df)
    return jsonify({'recommendations': recommendations.index.tolist()})

if __name__ == '__main__':
    app.run(debug=True, port=5500)
