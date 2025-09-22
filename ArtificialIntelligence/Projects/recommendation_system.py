#!/usr/bin/env python3
"""
Movie Recommendation System - Complete Implementation
AI Projects Series

This project demonstrates collaborative filtering, content-based filtering,
and hybrid recommendation approaches using machine learning techniques.

Author: AI Learning Assistant
Created: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class MovieRecommendationSystem:
    """
    Complete Movie Recommendation System implementing multiple approaches:
    1. Collaborative Filtering (User-based and Item-based)
    2. Content-based Filtering
    3. Matrix Factorization (NMF)
    4. Hybrid Recommendations
    """
    
    def __init__(self, n_recommendations=10):
        self.n_recommendations = n_recommendations
        self.user_movie_matrix = None
        self.movie_features = None
        self.tfidf_matrix = None
        self.nmf_model = None
        self.user_factors = None
        self.movie_factors = None
        
    def generate_sample_data(self, n_users=1000, n_movies=500, n_ratings=50000):
        """Generate realistic movie rating data for demonstration"""
        
        print("🎬 Generating Sample Movie Dataset...")
        
        # Generate movie metadata
        genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller']
        directors = [f'Director_{i}' for i in range(1, 51)]
        years = np.random.randint(1990, 2024, n_movies)
        
        movies_data = []
        for movie_id in range(1, n_movies + 1):
            # Each movie can have multiple genres
            movie_genres = np.random.choice(genres, size=np.random.randint(1, 4), replace=False)
            director = np.random.choice(directors)
            year = np.random.choice(years)
            
            movies_data.append({
                'movie_id': movie_id,
                'title': f'Movie_{movie_id}',
                'genres': '|'.join(movie_genres),
                'director': director,
                'year': year,
                'description': f"An exciting {movie_genres[0].lower()} film by {director} from {year}"
            })
        
        self.movies_df = pd.DataFrame(movies_data)
        
        # Generate user preferences (some users prefer certain genres)
        user_preferences = {}
        for user_id in range(1, n_users + 1):
            # Some users have strong genre preferences
            if np.random.random() < 0.7:  # 70% of users have preferences
                preferred_genres = np.random.choice(genres, size=np.random.randint(1, 3), replace=False)
                user_preferences[user_id] = preferred_genres
        
        # Generate ratings based on user preferences and movie popularity
        ratings_data = []
        movie_popularity = np.random.exponential(2, n_movies) + 1  # Some movies are more popular
        
        for _ in range(n_ratings):
            user_id = np.random.randint(1, n_users + 1)
            
            # Choose movie based on popularity and user preferences
            if user_id in user_preferences:
                # Prefer movies with user's favorite genres
                preferred_movies = []
                for idx, row in self.movies_df.iterrows():
                    movie_genres = row['genres'].split('|')
                    if any(genre in user_preferences[user_id] for genre in movie_genres):
                        preferred_movies.append(row['movie_id'])
                
                if preferred_movies and np.random.random() < 0.8:
                    movie_id = np.random.choice(preferred_movies)
                else:
                    # Sometimes choose random movie
                    movie_id = np.random.choice(self.movies_df['movie_id'].values, 
                                              p=movie_popularity/movie_popularity.sum())
            else:
                # Random user - choose based on popularity
                movie_id = np.random.choice(self.movies_df['movie_id'].values, 
                                          p=movie_popularity/movie_popularity.sum())
            
            # Generate rating based on user preference
            if user_id in user_preferences:
                movie_genres = self.movies_df[self.movies_df['movie_id'] == movie_id]['genres'].iloc[0].split('|')
                if any(genre in user_preferences[user_id] for genre in movie_genres):
                    # Higher rating for preferred genres
                    rating = np.random.choice([3, 4, 5], p=[0.2, 0.4, 0.4])
                else:
                    # Normal distribution for non-preferred
                    rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.4, 0.2, 0.1])
            else:
                # Random user - normal distribution
                rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.15, 0.3, 0.25, 0.2])
            
            ratings_data.append({
                'user_id': user_id,
                'movie_id': movie_id,
                'rating': rating,
                'timestamp': np.random.randint(1000000000, 1700000000)  # Random timestamp
            })
        
        self.ratings_df = pd.DataFrame(ratings_data)
        
        # Remove duplicate ratings (keep the latest)
        self.ratings_df = self.ratings_df.sort_values('timestamp').drop_duplicates(
            subset=['user_id', 'movie_id'], keep='last'
        )
        
        print(f"✅ Generated {len(self.ratings_df)} ratings for {n_users} users and {n_movies} movies")
        print(f"   Average rating: {self.ratings_df['rating'].mean():.2f}")
        print(f"   Rating distribution: {dict(self.ratings_df['rating'].value_counts().sort_index())}")
        
        return self.ratings_df, self.movies_df
    
    def create_user_movie_matrix(self):
        """Create user-movie rating matrix"""
        
        self.user_movie_matrix = self.ratings_df.pivot_table(
            index='user_id', columns='movie_id', values='rating', fill_value=0
        )
        
        print(f"\n📊 User-Movie Matrix: {self.user_movie_matrix.shape}")
        print(f"   Sparsity: {(self.user_movie_matrix == 0).sum().sum() / self.user_movie_matrix.size * 100:.1f}%")
        
        return self.user_movie_matrix
    
    def collaborative_filtering_user_based(self, target_user, n_similar_users=50):
        """User-based collaborative filtering"""
        
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Calculate user similarity using cosine similarity
        user_similarity = cosine_similarity(self.user_movie_matrix)
        user_similarity_df = pd.DataFrame(
            user_similarity, 
            index=self.user_movie_matrix.index, 
            columns=self.user_movie_matrix.index
        )
        
        # Find similar users (excluding the target user)
        similar_users = user_similarity_df[target_user].sort_values(ascending=False)[1:n_similar_users+1]
        
        # Get movies rated by similar users but not by target user
        target_user_movies = set(self.user_movie_matrix.loc[target_user][
            self.user_movie_matrix.loc[target_user] > 0
        ].index)
        
        recommendations = {}
        
        for movie_id in self.user_movie_matrix.columns:
            if movie_id not in target_user_movies:
                # Calculate weighted average rating
                weighted_ratings = []
                similarity_weights = []
                
                for similar_user in similar_users.index:
                    if self.user_movie_matrix.loc[similar_user, movie_id] > 0:
                        weighted_ratings.append(self.user_movie_matrix.loc[similar_user, movie_id])
                        similarity_weights.append(similar_users[similar_user])
                
                if weighted_ratings:
                    predicted_rating = np.average(weighted_ratings, weights=similarity_weights)
                    recommendations[movie_id] = predicted_rating
        
        # Sort recommendations by predicted rating
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:self.n_recommendations], similar_users
    
    def collaborative_filtering_item_based(self, target_user):
        """Item-based collaborative filtering"""
        
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Calculate item similarity using cosine similarity
        item_similarity = cosine_similarity(self.user_movie_matrix.T)
        item_similarity_df = pd.DataFrame(
            item_similarity,
            index=self.user_movie_matrix.columns,
            columns=self.user_movie_matrix.columns
        )
        
        # Get movies rated by target user
        target_user_ratings = self.user_movie_matrix.loc[target_user]
        rated_movies = target_user_ratings[target_user_ratings > 0]
        
        recommendations = {}
        
        for movie_id in self.user_movie_matrix.columns:
            if movie_id not in rated_movies.index:
                # Calculate weighted average based on similar movies
                weighted_ratings = []
                similarity_weights = []
                
                for rated_movie in rated_movies.index:
                    similarity = item_similarity_df.loc[movie_id, rated_movie]
                    if similarity > 0:
                        weighted_ratings.append(rated_movies[rated_movie])
                        similarity_weights.append(similarity)
                
                if weighted_ratings:
                    predicted_rating = np.average(weighted_ratings, weights=similarity_weights)
                    recommendations[movie_id] = predicted_rating
        
        # Sort recommendations by predicted rating
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:self.n_recommendations]
    
    def content_based_filtering(self, target_user):
        """Content-based filtering using movie features"""
        
        # Create content features from movie descriptions and genres
        movie_content = self.movies_df['description'] + ' ' + self.movies_df['genres'].str.replace('|', ' ')
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(movie_content)
        
        # Get user's rated movies and their ratings
        target_user_ratings = self.user_movie_matrix.loc[target_user]
        rated_movies = target_user_ratings[target_user_ratings > 0]
        
        if len(rated_movies) == 0:
            return []
        
        # Create user profile based on rated movies
        user_profile = np.zeros(self.tfidf_matrix.shape[1])
        
        for movie_id, rating in rated_movies.items():
            movie_idx = self.movies_df[self.movies_df['movie_id'] == movie_id].index[0]
            movie_features = self.tfidf_matrix[movie_idx].toarray().flatten()
            user_profile += movie_features * (rating - 3)  # Normalize around 3
        
        # Calculate similarity between user profile and all movies
        recommendations = {}
        
        for idx, row in self.movies_df.iterrows():
            movie_id = row['movie_id']
            if movie_id not in rated_movies.index:
                movie_features = self.tfidf_matrix[idx].toarray().flatten()
                similarity = cosine_similarity([user_profile], [movie_features])[0][0]
                recommendations[movie_id] = similarity
        
        # Sort recommendations by similarity
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:self.n_recommendations]
    
    def matrix_factorization_nmf(self, n_components=50):
        """Matrix factorization using Non-negative Matrix Factorization"""
        
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Apply NMF
        self.nmf_model = NMF(n_components=n_components, init='random', random_state=42)
        self.user_factors = self.nmf_model.fit_transform(self.user_movie_matrix)
        self.movie_factors = self.nmf_model.components_
        
        # Reconstruct the matrix
        reconstructed_matrix = np.dot(self.user_factors, self.movie_factors)
        
        print(f"📈 Matrix Factorization completed with {n_components} latent factors")
        print(f"   Reconstruction error: {self.nmf_model.reconstruction_err_:.4f}")
        
        return reconstructed_matrix
    
    def get_nmf_recommendations(self, target_user):
        """Get recommendations using matrix factorization"""
        
        if self.user_factors is None:
            self.matrix_factorization_nmf()
        
        # Get user index
        user_idx = list(self.user_movie_matrix.index).index(target_user)
        
        # Calculate predicted ratings
        predicted_ratings = np.dot(self.user_factors[user_idx], self.movie_factors)
        
        # Get movies not rated by user
        target_user_ratings = self.user_movie_matrix.loc[target_user]
        unrated_movies = target_user_ratings[target_user_ratings == 0].index
        
        recommendations = {}
        for movie_id in unrated_movies:
            movie_idx = list(self.user_movie_matrix.columns).index(movie_id)
            recommendations[movie_id] = predicted_ratings[movie_idx]
        
        # Sort recommendations by predicted rating
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:self.n_recommendations]
    
    def hybrid_recommendations(self, target_user, weights=[0.4, 0.3, 0.3]):
        """Hybrid recommendation combining multiple approaches"""
        
        print(f"\n🔗 Generating Hybrid Recommendations for User {target_user}")
        
        # Get recommendations from different approaches
        user_based_recs, _ = self.collaborative_filtering_user_based(target_user)
        item_based_recs = self.collaborative_filtering_item_based(target_user)
        content_recs = self.content_based_filtering(target_user)
        
        # Convert to dictionaries with normalized scores
        def normalize_scores(recs):
            if not recs:
                return {}
            scores = [score for _, score in recs]
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                return {movie_id: 1.0 for movie_id, _ in recs}
            return {
                movie_id: (score - min_score) / (max_score - min_score) 
                for movie_id, score in recs
            }
        
        user_based_dict = normalize_scores(user_based_recs)
        item_based_dict = normalize_scores(item_based_recs)
        content_dict = normalize_scores(content_recs)
        
        # Combine scores with weights
        all_movies = set(user_based_dict.keys()) | set(item_based_dict.keys()) | set(content_dict.keys())
        
        hybrid_scores = {}
        for movie_id in all_movies:
            score = (
                weights[0] * user_based_dict.get(movie_id, 0) +
                weights[1] * item_based_dict.get(movie_id, 0) +
                weights[2] * content_dict.get(movie_id, 0)
            )
            hybrid_scores[movie_id] = score
        
        # Sort by hybrid score
        sorted_recommendations = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_recommendations[:self.n_recommendations]
    
    def evaluate_recommendations(self, test_size=0.2):
        """Evaluate recommendation system performance"""
        
        print("\n📊 Evaluating Recommendation System...")
        
        # Split data into train and test
        train_data, test_data = train_test_split(self.ratings_df, test_size=test_size, random_state=42)
        
        # Create train matrix
        train_matrix = train_data.pivot_table(
            index='user_id', columns='movie_id', values='rating', fill_value=0
        )
        
        # Temporarily replace the main matrix for evaluation
        original_matrix = self.user_movie_matrix
        self.user_movie_matrix = train_matrix
        
        # Get predictions for test data
        predictions = []
        actuals = []
        
        # Sample a subset of test data for evaluation (to speed up the process)
        test_sample = test_data.sample(min(1000, len(test_data)), random_state=42)
        
        for _, row in test_sample.iterrows():
            user_id, movie_id, actual_rating = row['user_id'], row['movie_id'], row['rating']
            
            # Only evaluate if user and movie exist in train matrix
            if user_id in train_matrix.index and movie_id in train_matrix.columns:
                # Use matrix factorization for prediction
                if self.user_factors is None:
                    self.matrix_factorization_nmf()
                
                try:
                    user_idx = list(train_matrix.index).index(user_id)
                    movie_idx = list(train_matrix.columns).index(movie_id)
                    predicted_rating = np.dot(self.user_factors[user_idx], self.movie_factors[:, movie_idx])
                    
                    predictions.append(predicted_rating)
                    actuals.append(actual_rating)
                except (ValueError, IndexError):
                    continue
        
        # Restore original matrix
        self.user_movie_matrix = original_matrix
        
        if predictions:
            rmse = np.sqrt(mean_squared_error(actuals, predictions))
            mae = mean_absolute_error(actuals, predictions)
            
            print(f"   RMSE: {rmse:.4f}")
            print(f"   MAE: {mae:.4f}")
            print(f"   Evaluated on {len(predictions)} predictions")
            
            return {'rmse': rmse, 'mae': mae, 'n_predictions': len(predictions)}
        else:
            print("   No valid predictions could be made")
            return None
    
    def visualize_results(self, target_user):
        """Visualize recommendation results"""
        
        print(f"\n📈 Visualizing Results for User {target_user}")
        
        # Get recommendations from different methods
        user_based_recs, similar_users = self.collaborative_filtering_user_based(target_user)
        item_based_recs = self.collaborative_filtering_item_based(target_user)
        content_recs = self.content_based_filtering(target_user)
        hybrid_recs = self.hybrid_recommendations(target_user)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. User's rating distribution
        user_ratings = self.user_movie_matrix.loc[target_user]
        rated_movies = user_ratings[user_ratings > 0]
        
        axes[0, 0].hist(rated_movies.values, bins=5, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title(f'User {target_user} Rating Distribution')
        axes[0, 0].set_xlabel('Rating')
        axes[0, 0].set_ylabel('Number of Movies')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Similar users
        axes[0, 1].bar(range(len(similar_users[:10])), similar_users[:10].values, 
                      color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Top 10 Similar Users')
        axes[0, 1].set_xlabel('User Rank')
        axes[0, 1].set_ylabel('Similarity Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Recommendation scores comparison
        methods = ['User-Based', 'Item-Based', 'Content-Based', 'Hybrid']
        top_scores = [
            user_based_recs[0][1] if user_based_recs else 0,
            item_based_recs[0][1] if item_based_recs else 0,
            content_recs[0][1] if content_recs else 0,
            hybrid_recs[0][1] if hybrid_recs else 0
        ]
        
        bars = axes[1, 0].bar(methods, top_scores, color=['blue', 'green', 'orange', 'red'], alpha=0.7)
        axes[1, 0].set_title('Top Recommendation Scores by Method')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars, top_scores):
            if score > 0:
                axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                               f'{score:.3f}', ha='center', va='bottom')
        
        # 4. Genre distribution of recommendations
        if hybrid_recs:
            rec_movie_ids = [movie_id for movie_id, _ in hybrid_recs[:10]]
            rec_movies = self.movies_df[self.movies_df['movie_id'].isin(rec_movie_ids)]
            
            # Count genres
            genre_counts = {}
            for genres_str in rec_movies['genres']:
                for genre in genres_str.split('|'):
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1
            
            if genre_counts:
                genres, counts = zip(*sorted(genre_counts.items(), key=lambda x: x[1], reverse=True))
                axes[1, 1].bar(genres, counts, color='gold', alpha=0.7)
                axes[1, 1].set_title('Genre Distribution in Top 10 Recommendations')
                axes[1, 1].set_ylabel('Count')
                axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed recommendations
        print("\n🎯 Detailed Recommendations:")
        print("\nHybrid Recommendations (Top 5):")
        for i, (movie_id, score) in enumerate(hybrid_recs[:5], 1):
            movie_info = self.movies_df[self.movies_df['movie_id'] == movie_id].iloc[0]
            print(f"  {i}. {movie_info['title']} ({movie_info['year']})")
            print(f"     Genres: {movie_info['genres']}")
            print(f"     Score: {score:.4f}")
            print()
    
    def run_complete_analysis(self):
        """Run complete recommendation system analysis"""
        
        print("🚀 Running Complete Movie Recommendation System Analysis")
        print("=" * 60)
        
        # Generate sample data
        ratings_df, movies_df = self.generate_sample_data()
        
        # Create user-movie matrix
        self.create_user_movie_matrix()
        
        # Perform matrix factorization
        self.matrix_factorization_nmf()
        
        # Evaluate the system
        evaluation_results = self.evaluate_recommendations()
        
        # Choose a random user with sufficient ratings for demonstration
        users_with_ratings = self.ratings_df.groupby('user_id').size()
        active_users = users_with_ratings[users_with_ratings >= 10].index
        
        if len(active_users) > 0:
            target_user = np.random.choice(active_users)
            print(f"\n👤 Analyzing recommendations for User {target_user}")
            
            # Visualize results
            self.visualize_results(target_user)
            
            return {
                'target_user': target_user,
                'evaluation': evaluation_results,
                'data_stats': {
                    'n_users': len(self.ratings_df['user_id'].unique()),
                    'n_movies': len(self.ratings_df['movie_id'].unique()),
                    'n_ratings': len(self.ratings_df),
                    'sparsity': (self.user_movie_matrix == 0).sum().sum() / self.user_movie_matrix.size
                }
            }
        else:
            print("❌ No users with sufficient ratings found for analysis")
            return None

def main():
    """Main function to run the recommendation system"""
    
    print("🎬 Movie Recommendation System")
    print("Implementing Collaborative Filtering, Content-Based, and Hybrid Approaches")
    print("=" * 70)
    
    # Initialize recommendation system
    rec_system = MovieRecommendationSystem(n_recommendations=10)
    
    # Run complete analysis
    results = rec_system.run_complete_analysis()
    
    if results:
        print("\n✅ Analysis Complete!")
        print(f"   Target User: {results['target_user']}")
        print(f"   Dataset: {results['data_stats']['n_users']} users, {results['data_stats']['n_movies']} movies")
        print(f"   Total Ratings: {results['data_stats']['n_ratings']}")
        print(f"   Matrix Sparsity: {results['data_stats']['sparsity']*100:.1f}%")
        
        if results['evaluation']:
            print(f"   RMSE: {results['evaluation']['rmse']:.4f}")
            print(f"   MAE: {results['evaluation']['mae']:.4f}")
    
    return rec_system, results

if __name__ == "__main__":
    rec_system, analysis_results = main()