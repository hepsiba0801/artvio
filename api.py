"""
FastAPI Application for Artwork Recommendation System
Provides REST API endpoints for the artisan marketplace recommendation engine
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import uvicorn
import os

from recommendation_engine import ArtworkRecommendationEngine


# Pydantic models for API responses
class ArtworkInfo(BaseModel):
    """Model for artwork information"""
    artwork_id: int = Field(..., description="Unique identifier for the artwork")
    title: str = Field(..., description="Title of the artwork")
    category: str = Field(..., description="Category of the artwork")
    artist: str = Field(..., description="Name of the artist")
    similarity_score: Optional[float] = Field(None, description="Similarity score (0-1)")


class RecommendationResponse(BaseModel):
    """Model for recommendation API response"""
    query_artwork_id: int = Field(..., description="ID of the queried artwork")
    query_artwork_title: str = Field(..., description="Title of the queried artwork")
    recommendations: List[ArtworkInfo] = Field(..., description="List of recommended artworks")
    total_recommendations: int = Field(..., description="Number of recommendations returned")


class SearchResponse(BaseModel):
    """Model for artwork search response"""
    artworks: List[ArtworkInfo] = Field(..., description="List of artworks matching the search")
    total_results: int = Field(..., description="Total number of results")


class HealthResponse(BaseModel):
    """Model for health check response"""
    status: str = Field(..., description="Service status")
    message: str = Field(..., description="Status message")
    total_artworks: int = Field(..., description="Number of artworks in the system")


# Initialize FastAPI app
app = FastAPI(
    title="Artisan Marketplace Recommendation API",
    description="Content-based recommendation system for artworks using TF-IDF and cosine similarity",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable to store the recommendation engine
engine: Optional[ArtworkRecommendationEngine] = None


@app.on_event("startup")
async def startup_event():
    """
    Initialize and train the recommendation engine on startup
    """
    global engine
    
    print("Starting Artisan Marketplace Recommendation API...")
    print("Initializing recommendation engine...")
    
    # Check if pre-trained model exists
    model_path = "models/recommendation_engine.pkl"
    data_path = "data/artworks.csv"
    
    engine = ArtworkRecommendationEngine(data_path=data_path)
    
    if os.path.exists(model_path):
        print(f"Loading pre-trained model from {model_path}...")
        try:
            engine.load_model(model_path)
            print("Pre-trained model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Training new model...")
            engine.train(precompute_similarity=True)
            engine.save_model(model_path)
    else:
        print("No pre-trained model found. Training new model...")
        engine.train(precompute_similarity=True)
        engine.save_model(model_path)
    
    print("Recommendation engine ready!")
    print(f"Total artworks loaded: {len(engine.df)}")


@app.get("/", response_model=HealthResponse)
async def root():
    """
    Root endpoint - Health check
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    return HealthResponse(
        status="healthy",
        message="Artisan Marketplace Recommendation API is running",
        total_artworks=len(engine.df)
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    return HealthResponse(
        status="healthy",
        message="Service is operational",
        total_artworks=len(engine.df)
    )


@app.get("/recommendations/{artwork_id}", response_model=RecommendationResponse)
async def get_recommendations(
    artwork_id: int,
    limit: int = Query(5, ge=1, le=20, description="Number of recommendations to return")
):
    """
    Get artwork recommendations based on artwork ID
    
    Args:
        artwork_id: ID of the artwork to get recommendations for
        limit: Number of recommendations to return (1-20, default: 5)
        
    Returns:
        JSON response with recommended artworks
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        # Get the query artwork info
        query_artwork = engine.df[engine.df['artwork_id'] == artwork_id]
        
        if query_artwork.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Artwork with ID {artwork_id} not found"
            )
        
        query_title = query_artwork.iloc[0]['title']
        
        # Get recommendations
        recommendations_df = engine.get_recommendations_by_id(artwork_id, top_n=limit)
        
        # Convert to response model
        recommendations = [
            ArtworkInfo(
                artwork_id=int(row['artwork_id']),
                title=row['title'],
                category=row['category'],
                artist=row['artist'],
                similarity_score=float(row['similarity_score'])
            )
            for _, row in recommendations_df.iterrows()
        ]
        
        return RecommendationResponse(
            query_artwork_id=artwork_id,
            query_artwork_title=query_title,
            recommendations=recommendations,
            total_recommendations=len(recommendations)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")


@app.get("/recommendations/title/{title}", response_model=RecommendationResponse)
async def get_recommendations_by_title(
    title: str,
    limit: int = Query(5, ge=1, le=20, description="Number of recommendations to return")
):
    """
    Get artwork recommendations based on artwork title
    
    Args:
        title: Title of the artwork (supports partial matching)
        limit: Number of recommendations to return (1-20, default: 5)
        
    Returns:
        JSON response with recommended artworks
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        # Get recommendations
        recommendations_df = engine.get_recommendations_by_title(title, top_n=limit)
        
        # Get query artwork info
        query_artwork = engine.df[engine.df['title'].str.lower().str.contains(title.lower(), na=False)].iloc[0]
        
        # Convert to response model
        recommendations = [
            ArtworkInfo(
                artwork_id=int(row['artwork_id']),
                title=row['title'],
                category=row['category'],
                artist=row['artist'],
                similarity_score=float(row['similarity_score'])
            )
            for _, row in recommendations_df.iterrows()
        ]
        
        return RecommendationResponse(
            query_artwork_id=int(query_artwork['artwork_id']),
            query_artwork_title=query_artwork['title'],
            recommendations=recommendations,
            total_recommendations=len(recommendations)
        )
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")


@app.get("/artworks", response_model=SearchResponse)
async def list_artworks(
    category: Optional[str] = Query(None, description="Filter by category"),
    artist: Optional[str] = Query(None, description="Filter by artist name"),
    limit: int = Query(20, ge=1, le=100, description="Number of artworks to return"),
    offset: int = Query(0, ge=0, description="Number of artworks to skip")
):
    """
    List artworks with optional filtering
    
    Args:
        category: Filter artworks by category
        artist: Filter artworks by artist name (partial match)
        limit: Maximum number of results to return
        offset: Number of results to skip (for pagination)
        
    Returns:
        JSON response with list of artworks
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        # Start with all artworks
        filtered_df = engine.df.copy()
        
        # Apply filters
        if category:
            filtered_df = filtered_df[filtered_df['category'].str.lower() == category.lower()]
        
        if artist:
            filtered_df = filtered_df[filtered_df['artist'].str.lower().str.contains(artist.lower(), na=False)]
        
        # Get total count before pagination
        total_results = len(filtered_df)
        
        # Apply pagination
        filtered_df = filtered_df.iloc[offset:offset + limit]
        
        # Convert to response model
        artworks = [
            ArtworkInfo(
                artwork_id=int(row['artwork_id']),
                title=row['title'],
                category=row['category'],
                artist=row['artist']
            )
            for _, row in filtered_df.iterrows()
        ]
        
        return SearchResponse(
            artworks=artworks,
            total_results=total_results
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving artworks: {str(e)}")


@app.get("/artworks/{artwork_id}", response_model=ArtworkInfo)
async def get_artwork(artwork_id: int):
    """
    Get details of a specific artwork by ID
    
    Args:
        artwork_id: ID of the artwork
        
    Returns:
        JSON response with artwork details
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        artwork = engine.df[engine.df['artwork_id'] == artwork_id]
        
        if artwork.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Artwork with ID {artwork_id} not found"
            )
        
        artwork_data = artwork.iloc[0]
        
        return ArtworkInfo(
            artwork_id=int(artwork_data['artwork_id']),
            title=artwork_data['title'],
            category=artwork_data['category'],
            artist=artwork_data['artist']
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving artwork: {str(e)}")


@app.get("/categories")
async def get_categories():
    """
    Get list of all artwork categories
    
    Returns:
        JSON response with list of categories and their counts
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        categories = engine.df['category'].value_counts().to_dict()
        
        return {
            "categories": [
                {"name": category, "count": count}
                for category, count in categories.items()
            ],
            "total_categories": len(categories)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving categories: {str(e)}")


@app.get("/artists")
async def get_artists():
    """
    Get list of all artists
    
    Returns:
        JSON response with list of artists and their artwork counts
    """
    if engine is None or engine.df is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized")
    
    try:
        artists = engine.df['artist'].value_counts().to_dict()
        
        return {
            "artists": [
                {"name": artist, "artwork_count": count}
                for artist, count in artists.items()
            ],
            "total_artists": len(artists)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving artists: {str(e)}")


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
