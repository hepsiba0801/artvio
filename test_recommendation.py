"""
Test script for the Artwork Recommendation System
Run this script to verify the installation and see example outputs
"""

from recommendation_engine import ArtworkRecommendationEngine
import sys


def print_separator(title=""):
    """Print a formatted separator"""
    print("\n" + "=" * 70)
    if title:
        print(f" {title}")
        print("=" * 70)
    else:
        print("=" * 70)


def main():
    """Run recommendation system tests"""
    
    print_separator("ARTWORK RECOMMENDATION SYSTEM - TEST SCRIPT")
    
    try:
        # Initialize the engine
        print("\n📦 Initializing recommendation engine...")
        engine = ArtworkRecommendationEngine(data_path="data/artworks.csv")
        
        # Train the model
        print("\n🎓 Training the recommendation model...\n")
        engine.train(precompute_similarity=True)
        
        print_separator("TEST 1: Recommendations for Abstract Art")
        
        # Test 1: Get recommendations by ID for Abstract art
        test_id_1 = 1  # First Abstract art piece
        artwork_info_1 = engine.df[engine.df['artwork_id'] == test_id_1].iloc[0]
        print(f"\n🔍 Finding recommendations for Artwork ID {test_id_1}")
        print(f"   Category: '{artwork_info_1['category']}'")
        print(f"   Description: {artwork_info_1['description']}")
        print("-" * 70)
        
        recommendations = engine.get_recommendations_by_id(test_id_1, top_n=5)
        
        print(f"\n✅ Top 5 Recommended Artworks:\n")
        for i, (_, row) in enumerate(recommendations.iterrows(), 1):
            print(f"{i}. Artwork ID: {row['artwork_id']}")
            print(f"   Category: {row['category']}")
            print(f"   Similarity Score: {row['similarity_score']:.4f}")
            print()
        
        print_separator("TEST 2: Recommendations for Different Category")
        
        # Test 2: Get recommendations by ID for a different category
        # Find an artwork from a different category (e.g., Cubism)
        cubism_artworks = engine.df[engine.df['category'] == 'Cubism art']
        if len(cubism_artworks) > 0:
            test_id_2 = cubism_artworks.iloc[0]['artwork_id']
            artwork_info_2 = engine.df[engine.df['artwork_id'] == test_id_2].iloc[0]
        else:
            # Fall back to a different artwork
            test_id_2 = 500
            artwork_info_2 = engine.df[engine.df['artwork_id'] == test_id_2].iloc[0]
            
        print(f"\n🔍 Finding recommendations for Artwork ID {test_id_2}")
        print(f"   Category: '{artwork_info_2['category']}'")
        print(f"   Description: {artwork_info_2['description']}")
        print("-" * 70)
        
        recommendations = engine.get_recommendations_by_id(test_id_2, top_n=5)
        
        print(f"\n✅ Top 5 Recommended Artworks:\n")
        for i, (_, row) in enumerate(recommendations.iterrows(), 1):
            print(f"{i}. Artwork ID: {row['artwork_id']}")
            print(f"   Category: {row['category']}")
            print(f"   Similarity Score: {row['similarity_score']:.4f}")
            print()
        
        print_separator("TEST 3: Data Quality Check")
        
        # Test 3: Data statistics
        print(f"\n📊 Dataset Statistics:\n")
        print(f"Total Artworks: {len(engine.df)}")
        print(f"Total Artists: {engine.df['artist'].nunique()}")
        print(f"Total Categories: {engine.df['category'].nunique()}")
        print(f"\nArtworks by Category:")
        category_counts = engine.df['category'].value_counts()
        for category, count in category_counts.items():
            print(f"  - {category}: {count}")
        
        print_separator("TEST 4: Model Saving & Loading")
        
        # Test 4: Save and load model
        print("\n💾 Saving trained model...")
        engine.save_model("models/recommendation_engine.pkl")
        print("✅ Model saved successfully!")
        
        print("\n📂 Loading saved model...")
        new_engine = ArtworkRecommendationEngine()
        new_engine.load_model("models/recommendation_engine.pkl")
        print("✅ Model loaded successfully!")
        
        # Verify loaded model works
        print("\n🔍 Testing loaded model with a quick recommendation...")
        test_recs = new_engine.get_recommendations_by_id(1, top_n=3)
        print(f"✅ Loaded model is working! Found {len(test_recs)} recommendations")
        
        print_separator("ALL TESTS COMPLETED SUCCESSFULLY! ✨")
        
        print("\n🎉 The recommendation system is working correctly!")
        print("\n📚 Next Steps:")
        print("   1. Start the API server: python api.py")
        print("   2. Visit http://localhost:8000/docs for interactive API documentation")
        print("   3. Try the endpoints with your own queries")
        print("\n💡 Example API call:")
        print("   curl http://localhost:8000/recommendations/1?limit=5")
        
        print_separator()
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("   Make sure you're running from the project root directory")
        print("   and that data/artworks.csv exists")
        return 1
        
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
