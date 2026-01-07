from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
from datetime import datetime
import re

app = Flask(__name__)

# Global variables to store data
movies_df = None
credits_df = None
combined_df = None
similarity_matrix = None
tfidf_matrix = None

def load_data():
    """Load and preprocess the movie datasets"""
    global movies_df, credits_df, combined_df, similarity_matrix, tfidf_matrix
    
    # Load datasets
    # movies_df = pd.read_csv('tmdb_5000_movies.csv')
    # credits_df = pd.read_csv('tmdb_5000_credits.csv')
    
    # For demo purposes, creating sample data
    # Replace this with actual data loading
    movies_df = create_sample_movies_data()
    credits_df = create_sample_credits_data()
    
    # Merge datasets
    combined_df = movies_df.merge(credits_df, left_on='id', right_on='movie_id', how='left')
    
    # Preprocess data
    preprocess_data()
    
    # Create similarity matrix
    create_similarity_matrix()

def create_sample_movies_data():
    """Create sample movie data for demonstration"""
    sample_data = {
        'id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'title': ['Avatar', 'Pirates of the Caribbean', 'Spectre', 'The Dark Knight Rises', 
                 'John Carter', 'Spider-Man 3', 'Tangled', 'Avengers: Age of Ultron',
                 'Superman Returns', 'Quantum of Solace'],
        'overview': [
            'In the 22nd century, a paraplegic Marine is dispatched to the moon Pandora on a unique mission.',
            'Captain Barbossa, long believed to be dead, has come back to life and is headed to the edge of the Earth.',
            'A cryptic message from Bond\'s past sends him on a trail to uncover a sinister organization.',
            'Following the death of District Attorney Harvey Dent, Batman assumes responsibility for Dent\'s crimes.',
            'John Carter is a war-weary, former military captain who\'s inexplicably transported to the mysterious planet Barsoom.',
            'The seemingly invincible Spider-Man goes up against an all-new crop of villains.',
            'When the kingdom\'s most wanted-and most charming-bandit Flynn Rider.',
            'When Tony Stark tries to jumpstart a dormant peacekeeping program, things go awry.',
            'Superman returns to discover his five-year absence has allowed Lex Luthor to walk free.',
            'Betrayed by Vesper, the woman he loved, 007 fights the urge to make his latest mission personal.'
        ],
        'genres': [
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}]',
            '[{"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 28, "name": "Action"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 80, "name": "Crime"}]',
            '[{"id": 28, "name": "Action"}, {"id": 80, "name": "Crime"}, {"id": 18, "name": "Drama"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 14, "name": "Fantasy"}, {"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]',
            '[{"id": 16, "name": "Animation"}, {"id": 10751, "name": "Family"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 80, "name": "Crime"}]'
        ],
        'release_date': ['2009-12-10', '2007-05-19', '2015-10-26', '2012-07-16', '2012-03-07',
                        '2007-05-01', '2010-11-24', '2015-04-22', '2006-06-28', '2008-10-30'],
        'vote_average': [7.2, 6.9, 6.3, 7.6, 6.1, 6.2, 7.7, 7.3, 6.0, 6.3],
        'vote_count': [11800, 4500, 4466, 9106, 2124, 4890, 3894, 6767, 1400, 2965],
        'popularity': [150.437, 139.082, 107.376, 112.312, 43.926, 115.323, 48.681, 134.279, 36.803, 56.667],
        'budget': [237000000, 300000000, 245000000, 250000000, 263700000, 258000000, 260000000, 280000000, 270000000, 200000000],
        'revenue': [2787965087, 961000000, 880674609, 1084939099, 284139100, 890871626, 591794936, 1405403694, 391081192, 586090727],
        'runtime': [162, 169, 148, 165, 132, 139, 100, 141, 154, 106],
        'original_language': ['en', 'en', 'en', 'en', 'en', 'en', 'en', 'en', 'en', 'en'],
        'production_countries': [
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "GB", "name": "United Kingdom"}, {"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "US", "name": "United States of America"}]',
            '[{"iso_3166_1": "GB", "name": "United Kingdom"}, {"iso_3166_1": "US", "name": "United States of America"}]'
        ],
        'poster_path': ['/jRXYjXNq0Cs2TcJjLkki24MLp7u.jpg', '/tkt9oCyc05fcOpbhd8wKBw2my5j.jpg',
                       '/hE24GYddaxB9MVZl1CaiI86M3kp.jpg', '/hr0L2aueqlP2BYUblTTjmtn0hw4.jpg',
                       '/dCsgrjSfSaHMJKhKKlP8K0nRy7P.jpg', '/qFmwhVUoUSXjkKRmca5yGDEXBIj.jpg',
                       '/ym7Kst6a4uodryxqbGOxmewF235.jpg', '/t90Y3G8UGQp0f0DrP60wRu9gfrH.jpg',
                       '/qIegbn6DSUYmggfwxOBNOVS35q.jpg', '/qbhxes7FkyyqEUDCmzUi8gK0TlA.jpg']
    }
    return pd.DataFrame(sample_data)

def create_sample_credits_data():
    """Create sample credits data for demonstration"""
    sample_data = {
        'movie_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'cast': [
            '[{"cast_id": 242, "character": "Jake Sully", "name": "Sam Worthington"}]',
            '[{"cast_id": 1, "character": "Captain Jack Sparrow", "name": "Johnny Depp"}]',
            '[{"cast_id": 1, "character": "James Bond", "name": "Daniel Craig"}]',
            '[{"cast_id": 2, "character": "Bruce Wayne / Batman", "name": "Christian Bale"}]',
            '[{"cast_id": 5, "character": "John Carter", "name": "Taylor Kitsch"}]',
            '[{"cast_id": 4, "character": "Peter Parker / Spider-Man", "name": "Tobey Maguire"}]',
            '[{"cast_id": 1, "character": "Rapunzel (voice)", "name": "Mandy Moore"}]',
            '[{"cast_id": 1, "character": "Tony Stark / Iron Man", "name": "Robert Downey Jr."}]',
            '[{"cast_id": 1, "character": "Clark Kent / Superman", "name": "Brandon Routh"}]',
            '[{"cast_id": 1, "character": "James Bond", "name": "Daniel Craig"}]'
        ],
        'crew': [
            '[{"job": "Director", "name": "James Cameron"}]',
            '[{"job": "Director", "name": "Gore Verbinski"}]',
            '[{"job": "Director", "name": "Sam Mendes"}]',
            '[{"job": "Director", "name": "Christopher Nolan"}]',
            '[{"job": "Director", "name": "Andrew Stanton"}]',
            '[{"job": "Director", "name": "Sam Raimi"}]',
            '[{"job": "Director", "name": "Nathan Greno"}]',
            '[{"job": "Director", "name": "Joss Whedon"}]',
            '[{"job": "Director", "name": "Bryan Singer"}]',
            '[{"job": "Director", "name": "Marc Forster"}]'
        ]
    }
    return pd.DataFrame(sample_data)

def preprocess_data():
    """Preprocess the combined data"""
    global combined_df
    
    # Parse JSON fields
    combined_df['genres_list'] = combined_df['genres'].apply(parse_json_field)
    combined_df['countries_list'] = combined_df['production_countries'].apply(parse_json_field)
    combined_df['cast_list'] = combined_df['cast'].apply(parse_json_field)
    combined_df['crew_list'] = combined_df['crew'].apply(parse_json_field)
    
    # Extract main genre
    combined_df['main_genre'] = combined_df['genres_list'].apply(lambda x: x[0] if x else 'Unknown')
    
    # Extract year from release_date
    combined_df['year'] = pd.to_datetime(combined_df['release_date']).dt.year
    
    # Create content type (for now, all are movies)
    combined_df['content_type'] = 'movie'
    
    # Create combined features for similarity
    combined_df['combined_features'] = combined_df.apply(create_combined_features, axis=1)

def parse_json_field(field):
    """Parse JSON string fields and extract names"""
    try:
        data = eval(field)  # In production, use json.loads() with proper error handling
        if isinstance(data, list):
            return [item.get('name', '') for item in data if 'name' in item]
        return []
    except:
        return []

def create_combined_features(row):
    """Create combined features for similarity calculation"""
    features = []
    
    # Add genres
    if row['genres_list']:
        features.extend(row['genres_list'])
    
    # Add cast (first 3 actors)
    if row['cast_list']:
        features.extend(row['cast_list'][:3])
    
    # Add director
    if row['crew_list']:
        features.extend(row['crew_list'][:1])
    
    # Add overview keywords
    if pd.notna(row['overview']):
        # Simple keyword extraction
        overview_words = row['overview'].lower().split()
        # Filter out common words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
        keywords = [word for word in overview_words if word not in stop_words and len(word) > 3]
        features.extend(keywords[:5])  # Top 5 keywords
    
    return ' '.join(features)

def create_similarity_matrix():
    """Create similarity matrix for recommendations"""
    global similarity_matrix, tfidf_matrix
    
    # Create TF-IDF matrix
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(combined_df['combined_features'])
    
    # Calculate cosine similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)

def get_recommendations(movie_id, num_recommendations=5):
    """Get movie recommendations based on similarity"""
    try:
        # Find movie index
        movie_idx = combined_df[combined_df['id'] == movie_id].index[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(similarity_matrix[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top recommendations (excluding the movie itself)
        movie_indices = [i[0] for i in sim_scores[1:num_recommendations+1]]
        
        # Return recommended movies
        recommendations = combined_df.iloc[movie_indices][['id', 'title', 'poster_path', 'vote_average', 'year']].to_dict('records')
        return recommendations
    except:
        return []

@app.route('/')
def index():
    """Main page"""
    # Get featured movies (top rated)
    featured_movies = combined_df.nlargest(12, 'vote_average')[['id', 'title', 'poster_path', 'vote_average', 'year', 'main_genre']].to_dict('records')
    
    # Get unique genres for filter
    all_genres = []
    for genres in combined_df['genres_list']:
        all_genres.extend(genres)
    unique_genres = sorted(list(set(all_genres)))
    
    # Get unique countries
    all_countries = []
    for countries in combined_df['countries_list']:
        all_countries.extend(countries)
    unique_countries = sorted(list(set(all_countries)))
    
    # Get year range
    min_year = int(combined_df['year'].min())
    max_year = int(combined_df['year'].max())
    
    return render_template('index.html', 
                         movies=featured_movies, 
                         genres=unique_genres,
                         countries=unique_countries,
                         min_year=min_year,
                         max_year=max_year)

@app.route('/movie/<int:movie_id>')
def movie_detail(movie_id):
    """Movie detail page"""
    import json
    print(f"DEBUG: movie_detail called with movie_id={movie_id}")
    movie = combined_df[combined_df['id'] == movie_id].iloc[0].to_dict()
    print(f"DEBUG: movie data fetched: {movie}")
    
    # Parse JSON strings for cast, crew, and production countries
    try:
        movie['cast'] = json.loads(movie['cast']) if 'cast' in movie else []
    except Exception as e:
        print(f"DEBUG: Error parsing cast JSON: {e}")
        movie['cast'] = []
    try:
        movie['crew'] = json.loads(movie['crew']) if 'crew' in movie else []
    except Exception as e:
        print(f"DEBUG: Error parsing crew JSON: {e}")
        movie['crew'] = []
    try:
        movie['production_countries'] = json.loads(movie['production_countries']) if 'production_countries' in movie else []
    except Exception as e:
        print(f"DEBUG: Error parsing production_countries JSON: {e}")
        movie['production_countries'] = []
    
    # Extract cast names (first 3)
    cast_list = []
    if isinstance(movie['cast'], list):
        for c in movie['cast'][:3]:
            if isinstance(c, dict) and 'name' in c:
                cast_list.append(c['name'])
            else:
                cast_list.append(str(c))
    movie['cast'] = cast_list
    
    # Extract director name (first crew member)
    director_name = 'N/A'
    if isinstance(movie['crew'], list) and len(movie['crew']) > 0:
        first_crew = movie['crew'][0]
        if isinstance(first_crew, dict) and 'name' in first_crew:
            director_name = first_crew['name']
        else:
            director_name = str(first_crew)
    movie['crew'] = director_name
    
    # Extract production country names
    country_names = []
    if isinstance(movie['production_countries'], list):
        for country in movie['production_countries']:
            if isinstance(country, dict) and 'name' in country:
                country_names.append(country['name'])
            else:
                country_names.append(str(country))
    movie['production_countries'] = country_names
    
    # Get recommendations
    recommendations = get_recommendations(movie_id)
    
    return render_template('movie_detail.html', movie=movie, recommendations=recommendations)

@app.route('/search')
def search():
    """Search movies"""
    query = request.args.get('q', '')
    content_type = request.args.get('type', 'all')
    genre = request.args.get('genre', '')
    country = request.args.get('country', '')
    year_from = request.args.get('year_from', '')
    year_to = request.args.get('year_to', '')
    sort_by = request.args.get('sort', 'popularity')
    
    # Start with all movies
    filtered_df = combined_df.copy()
    
    # Apply search query
    if query:
        mask = (filtered_df['title'].str.contains(query, case=False, na=False) | 
                filtered_df['overview'].str.contains(query, case=False, na=False))
        filtered_df = filtered_df[mask]
    
    # Apply content type filter (for future expansion)
    if content_type != 'all':
        filtered_df = filtered_df[filtered_df['content_type'] == content_type]
    
    # Apply genre filter
    if genre:
        mask = filtered_df['genres_list'].apply(lambda x: genre in x)
        filtered_df = filtered_df[mask]
    
    # Apply country filter
    if country:
        mask = filtered_df['countries_list'].apply(lambda x: country in x)
        filtered_df = filtered_df[mask]
    
    # Apply year filter
    if year_from:
        filtered_df = filtered_df[filtered_df['year'] >= int(year_from)]
    if year_to:
        filtered_df = filtered_df[filtered_df['year'] <= int(year_to)]
    
    # Sort results
    if sort_by == 'title':
        filtered_df = filtered_df.sort_values('title')
    elif sort_by == 'year':
        filtered_df = filtered_df.sort_values('year', ascending=False)
    elif sort_by == 'rating':
        filtered_df = filtered_df.sort_values('vote_average', ascending=False)
    else:  # popularity
        filtered_df = filtered_df.sort_values('popularity', ascending=False)
    
    # Get results
    movies = filtered_df[['id', 'title', 'poster_path', 'vote_average', 'year', 'main_genre']].head(50).to_dict('records')
    
    return jsonify({
        'movies': movies,
        'total': len(filtered_df)
    })

@app.route('/filter_options')
def filter_options():
    """Get filter options"""
    # Get unique genres
    all_genres = []
    for genres in combined_df['genres_list']:
        all_genres.extend(genres)
    unique_genres = sorted(list(set(all_genres)))
    
    # Get unique countries
    all_countries = []
    for countries in combined_df['countries_list']:
        all_countries.extend(countries)
    unique_countries = sorted(list(set(all_countries)))
    
    # Get year range
    min_year = int(combined_df['year'].min())
    max_year = int(combined_df['year'].max())
    
    return jsonify({
        'genres': unique_genres,
        'countries': unique_countries,
        'min_year': min_year,
        'max_year': max_year
    })

if __name__ == '__main__':
    # Load data on startup
    load_data()
    app.run(debug=True)