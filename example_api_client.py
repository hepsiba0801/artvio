"""
Example API Client for Artwork Recommendation System
Demonstrates how to interact with the FastAPI endpoints from Python
"""

import requests
import json
from typing import Optional, List, Dict


class ArtworkAPIClient:
    """
    Client for interacting with the Artwork Recommendation API
    """
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the API client
        
        Args:
            base_url: Base URL of the API server
        """
        self.base_url = base_url.rstrip('/')
    
    def check_health(self) -> Dict:
        """Check if the API is healthy and running"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def get_recommendations_by_id(self, artwork_id: int, limit: int = 5) -> Dict:
        """
        Get artwork recommendations based on artwork ID
        
        Args:
            artwork_id: ID of the artwork
            limit: Number of recommendations to return
            
        Returns:
            Dictionary containing recommendations
        """
        response = requests.get(
            f"{self.base_url}/recommendations/{artwork_id}",
            params={"limit": limit}
        )
        response.raise_for_status()
        return response.json()
    
    def get_recommendations_by_title(self, title: str, limit: int = 5) -> Dict:
        """
        Get artwork recommendations based on title
        
        Args:
            title: Title of the artwork (supports partial matching)
            limit: Number of recommendations to return
            
        Returns:
            Dictionary containing recommendations
        """
        response = requests.get(
            f"{self.base_url}/recommendations/title/{title}",
            params={"limit": limit}
        )
        response.raise_for_status()
        return response.json()
    
    def get_artwork(self, artwork_id: int) -> Dict:
        """
        Get details of a specific artwork
        
        Args:
            artwork_id: ID of the artwork
            
        Returns:
            Dictionary containing artwork details
        """
        response = requests.get(f"{self.base_url}/artworks/{artwork_id}")
        response.raise_for_status()
        return response.json()
    
    def list_artworks(self, 
                     category: Optional[str] = None,
                     artist: Optional[str] = None,
                     limit: int = 20,
                     offset: int = 0) -> Dict:
        """
        List artworks with optional filtering
        
        Args:
            category: Filter by category
            artist: Filter by artist name
            limit: Maximum number of results
            offset: Number of results to skip
            
        Returns:
            Dictionary containing list of artworks
        """
        params = {"limit": limit, "offset": offset}
        if category:
            params["category"] = category
        if artist:
            params["artist"] = artist
        
        response = requests.get(f"{self.base_url}/artworks", params=params)
        response.raise_for_status()
        return response.json()
    
    def get_categories(self) -> Dict:
        """Get list of all artwork categories"""
        response = requests.get(f"{self.base_url}/categories")
        response.raise_for_status()
        return response.json()
    
    def get_artists(self) -> Dict:
        """Get list of all artists"""
        response = requests.get(f"{self.base_url}/artists")
        response.raise_for_status()
        return response.json()
    
    def print_recommendations(self, result: Dict):
        """Pretty print recommendations"""
        print(f"\n🎨 Query Artwork: {result['query_artwork_title']} (ID: {result['query_artwork_id']})")
        print(f"📊 Found {result['total_recommendations']} recommendations\n")
        print("-" * 70)
        
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"\n{i}. {rec['title']}")
            print(f"   Artist: {rec['artist']}")
            print(f"   Category: {rec['category']}")
            print(f"   Similarity: {rec['similarity_score']:.4f}")


def main():
    """
    Example usage of the API client
    Make sure the API server is running before executing this script!
    """
    print("=" * 70)
    print("ARTWORK RECOMMENDATION API CLIENT - EXAMPLES")
    print("=" * 70)
    
    # Initialize client
    client = ArtworkAPIClient()
    
    try:
        # Check if API is running
        print("\n1️⃣  Checking API health...")
        health = client.check_health()
        print(f"   ✅ API Status: {health['status']}")
        print(f"   📊 Total Artworks: {health['total_artworks']}")
        
        # Get recommendations by ID
        print("\n2️⃣  Getting recommendations by artwork ID...")
        recommendations = client.get_recommendations_by_id(artwork_id=1, limit=5)
        client.print_recommendations(recommendations)
        
        # Get recommendations by title
        print("\n\n3️⃣  Getting recommendations by title...")
        recommendations = client.get_recommendations_by_title("Mountain", limit=5)
        client.print_recommendations(recommendations)
        
        # Get artwork details
        print("\n\n4️⃣  Getting artwork details...")
        artwork = client.get_artwork(artwork_id=7)
        print(f"   Title: {artwork['title']}")
        print(f"   Artist: {artwork['artist']}")
        print(f"   Category: {artwork['category']}")
        
        # List artworks by category
        print("\n\n5️⃣  Listing artworks in 'Painting' category...")
        artworks = client.list_artworks(category="Painting", limit=5)
        print(f"   Found {artworks['total_results']} paintings")
        print("   First 5 results:")
        for i, artwork in enumerate(artworks['artworks'], 1):
            print(f"   {i}. {artwork['title']} by {artwork['artist']}")
        
        # Get all categories
        print("\n\n6️⃣  Getting all categories...")
        categories = client.get_categories()
        print(f"   Total categories: {categories['total_categories']}")
        for cat in categories['categories'][:5]:
            print(f"   - {cat['name']}: {cat['count']} artworks")
        
        # Get all artists
        print("\n\n7️⃣  Getting all artists...")
        artists = client.get_artists()
        print(f"   Total artists: {artists['total_artists']}")
        for artist in artists['artists'][:5]:
            print(f"   - {artist['name']}: {artist['artwork_count']} artworks")
        
        print("\n" + "=" * 70)
        print("✨ All examples completed successfully!")
        print("=" * 70)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Error: Cannot connect to API server")
        print("   Make sure the API server is running:")
        print("   Run: python api.py")
        
    except requests.exceptions.HTTPError as e:
        print(f"\n❌ HTTP Error: {e}")
        print(f"   Response: {e.response.text}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
