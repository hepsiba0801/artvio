"""
Content-Based Recommendation Engine for Artisan Marketplace
Uses TF-IDF vectorization and cosine similarity to recommend similar artworks
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Union, Optional
import pickle
import os


class ArtworkRecommendationEngine:
    """
    Content-based recommendation system for artworks using TF-IDF and cosine similarity.
    Optimized for scalability with sparse matrix operations.
    """
    
    def __init__(self, data_path: str = "data/artworks.csv"):
        """
        Initialize the recommendation engine.
        
        Args:
            data_path: Path to the CSV file containing artwork data
        """
        self.data_path = data_path
        self.df = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.similarity_matrix = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load artwork dataset from CSV file.
        
        Returns:
            DataFrame containing artwork information
        """
        print(f"Loading data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path)
        print(f"Loaded {len(self.df)} artworks")
        return self.df
    
    def preprocess_data(self) -> pd.DataFrame:
        """
        Preprocess the dataset by:
        - Removing duplicates
        - Handling missing values
        - Creating combined text features
        
        Returns:
            Preprocessed DataFrame
        """
        print("Preprocessing data...")
        
        # Check initial data quality
        initial_count = len(self.df)
        print(f"Initial artwork count: {initial_count}")
        
        # Remove duplicate artworks based on title and artist
        self.df = self.df.drop_duplicates(subset=['title', 'artist'], keep='first')
        duplicates_removed = initial_count - len(self.df)
        if duplicates_removed > 0:
            print(f"Removed {duplicates_removed} duplicate artworks")
        
        # Handle missing values
        missing_counts = self.df.isnull().sum()
        if missing_counts.any():
            print("Missing values found:")
            print(missing_counts[missing_counts > 0])
        
        # Fill missing values with empty strings for text fields
        text_columns = ['title', 'description', 'category', 'artist']
        for col in text_columns:
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna('')
        
        # Create combined text feature for recommendation
        # Combine title (weighted more), description, category, and artist
        # Title appears 3 times to give it more weight in similarity
        self.df['combined_features'] = (
            self.df['title'] + ' ' + 
            self.df['title'] + ' ' + 
            self.df['title'] + ' ' + 
            self.df['description'] + ' ' + 
            self.df['category'] + ' ' + 
            self.df['artist']
        )
        
        # Clean the combined text (lowercase, remove extra spaces)
        self.df['combined_features'] = self.df['combined_features'].str.lower().str.strip()
        
        print(f"Preprocessed {len(self.df)} artworks")
        return self.df
    
    def build_tfidf_matrix(self, max_features: int = 5000, 
                          min_df: int = 1, 
                          max_df: float = 0.8) -> None:
        """
        Build TF-IDF matrix from combined text features.
        Optimized for scalability with configurable parameters.
        
        Args:
            max_features: Maximum number of features (vocabulary size)
            min_df: Minimum document frequency (ignore rare terms)
            max_df: Maximum document frequency (ignore common terms)
        """
        print("Building TF-IDF matrix...")
        
        # Initialize TF-IDF Vectorizer with optimization parameters
        # - stop_words='english': Remove common words
        # - ngram_range=(1,2): Use both unigrams and bigrams
        # - max_features: Limit vocabulary size for scalability
        # - min_df: Ignore very rare terms
        # - max_df: Ignore very common terms (like stopwords)
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit and transform the combined features
        # This creates a sparse matrix for memory efficiency
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.df['combined_features']
        )
        
        print(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        print(f"Matrix sparsity: {(1 - self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])) * 100:.2f}%")
    
    def compute_similarity_matrix(self) -> None:
        """
        Compute cosine similarity matrix between all artworks.
        Uses sparse matrix operations for efficiency.
        
        For large datasets (>10000 artworks), consider computing similarities on-demand
        instead of precomputing the full matrix.
        """
        print("Computing cosine similarity matrix...")
        
        # Compute pairwise cosine similarity
        # For scalability with very large datasets (>10k artworks),
        # consider computing similarities on-demand instead
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        print(f"Similarity matrix shape: {self.similarity_matrix.shape}")
    
    def get_recommendations_by_id(self, artwork_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Get top N similar artworks based on artwork ID.
        
        Args:
            artwork_id: ID of the artwork to find recommendations for
            top_n: Number of recommendations to return (default: 5)
            
        Returns:
            DataFrame containing recommended artworks with similarity scores
        """
        # Check if artwork_id exists
        if artwork_id not in self.df['artwork_id'].values:
            raise ValueError(f"Artwork ID {artwork_id} not found in dataset")
        
        # Get the index of the artwork in the dataframe
        idx = self.df[self.df['artwork_id'] == artwork_id].index[0]
        
        # Get similarity scores for this artwork with all others
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        
        # Sort by similarity score in descending order
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Exclude the artwork itself (first item) and get top N
        # +1 to account for excluding the original artwork
        similarity_scores = similarity_scores[1:top_n + 1]
        
        # Get indices of recommended artworks
        recommended_indices = [i[0] for i in similarity_scores]
        recommended_scores = [i[1] for i in similarity_scores]
        
        # Create recommendations dataframe
        recommendations = self.df.iloc[recommended_indices].copy()
        recommendations['similarity_score'] = recommended_scores
        
        return recommendations[['artwork_id', 'title', 'category', 'artist', 'similarity_score']]
    
    def get_recommendations_by_title(self, title: str, top_n: int = 5) -> pd.DataFrame:
        """
        Get top N similar artworks based on artwork title.
        
        Args:
            title: Title of the artwork (case-insensitive, partial match supported)
            top_n: Number of recommendations to return (default: 5)
            
        Returns:
            DataFrame containing recommended artworks with similarity scores
        """
        # Find artwork by title (case-insensitive partial match)
        matches = self.df[self.df['title'].str.lower().str.contains(title.lower(), na=False)]
        
        if len(matches) == 0:
            raise ValueError(f"No artwork found with title containing '{title}'")
        
        if len(matches) > 1:
            print(f"Warning: Multiple artworks found matching '{title}'. Using the first match:")
            print(matches[['artwork_id', 'title', 'artist']].to_string(index=False))
        
        # Use the first match
        artwork_id = matches.iloc[0]['artwork_id']
        
        return self.get_recommendations_by_id(artwork_id, top_n)
    
    def get_recommendations_on_demand(self, artwork_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Compute recommendations on-demand without precomputing full similarity matrix.
        More memory efficient for large datasets.
        
        Args:
            artwork_id: ID of the artwork to find recommendations for
            top_n: Number of recommendations to return (default: 5)
            
        Returns:
            DataFrame containing recommended artworks with similarity scores
        """
        # Check if artwork_id exists
        if artwork_id not in self.df['artwork_id'].values:
            raise ValueError(f"Artwork ID {artwork_id} not found in dataset")
        
        # Get the index of the artwork
        idx = self.df[self.df['artwork_id'] == artwork_id].index[0]
        
        # Compute similarity only for this artwork against all others
        artwork_vector = self.tfidf_matrix[idx]
        similarities = cosine_similarity(artwork_vector, self.tfidf_matrix)[0]
        
        # Get top N similar artworks (excluding itself)
        similar_indices = similarities.argsort()[::-1][1:top_n + 1]
        similarity_scores = similarities[similar_indices]
        
        # Create recommendations dataframe
        recommendations = self.df.iloc[similar_indices].copy()
        recommendations['similarity_score'] = similarity_scores
        
        return recommendations[['artwork_id', 'title', 'category', 'artist', 'similarity_score']]
    
    def train(self, precompute_similarity: bool = True) -> None:
        """
        Train the recommendation engine by loading, preprocessing data,
        and building the TF-IDF matrix.
        
        Args:
            precompute_similarity: Whether to precompute full similarity matrix
                                  Set to False for large datasets to save memory
        """
        print("=" * 60)
        print("Training Artwork Recommendation Engine")
        print("=" * 60)
        
        # Load and preprocess data
        self.load_data()
        self.preprocess_data()
        
        # Build TF-IDF matrix
        self.build_tfidf_matrix()
        
        # Optionally precompute similarity matrix
        if precompute_similarity:
            self.compute_similarity_matrix()
            print("\nRecommendation engine trained successfully!")
            print("Using precomputed similarity matrix for fast recommendations.")
        else:
            print("\nRecommendation engine trained successfully!")
            print("Similarities will be computed on-demand for better memory efficiency.")
        
        print("=" * 60)
    
    def save_model(self, filepath: str = "models/recommendation_engine.pkl") -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'df': self.df,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'similarity_matrix': self.similarity_matrix
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = "models/recommendation_engine.pkl") -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.df = model_data['df']
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.tfidf_matrix = model_data['tfidf_matrix']
        self.similarity_matrix = model_data['similarity_matrix']
        
        print(f"Model loaded from {filepath}")
        print(f"Loaded {len(self.df)} artworks")


def main():
    """
    Example usage of the recommendation engine
    """
    # Initialize and train the engine
    engine = ArtworkRecommendationEngine(data_path="data/artworks.csv")
    engine.train(precompute_similarity=True)
    
    print("\n" + "=" * 60)
    print("EXAMPLE RECOMMENDATIONS")
    print("=" * 60)
    
    # Example 1: Get recommendations by title
    print("\n>>> Recommendations for 'Village Landscape':")
    print("-" * 60)
    recommendations = engine.get_recommendations_by_title("Village Landscape", top_n=5)
    for idx, row in recommendations.iterrows():
        print(f"{idx + 1}. {row['title']}")
        print(f"   Artist: {row['artist']} | Category: {row['category']}")
        print(f"   Similarity Score: {row['similarity_score']:.4f}")
        print()
    
    # Example 2: Get recommendations by artwork ID
    print("\n>>> Recommendations for Artwork ID 7 (Mountain Valley Vista):")
    print("-" * 60)
    recommendations = engine.get_recommendations_by_id(7, top_n=5)
    for idx, row in recommendations.iterrows():
        print(f"{idx + 1}. {row['title']}")
        print(f"   Artist: {row['artist']} | Category: {row['category']}")
        print(f"   Similarity Score: {row['similarity_score']:.4f}")
        print()
    
    # Save the trained model
    engine.save_model("models/recommendation_engine.pkl")


if __name__ == "__main__":
    main()
