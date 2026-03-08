# Artisan Marketplace Recommendation System

A content-based recommendation system for an online artisan marketplace that suggests similar artworks to users based on textual features using TF-IDF vectorization and cosine similarity.

## 🎯 Overview

This recommendation system analyzes artwork descriptions, titles, categories, and artist information to find and recommend similar artworks. It's designed to:

- **Help buyers discover** artworks similar to ones they're interested in
- **Increase visibility** for artisans by surfacing their work to interested buyers
- **Scale efficiently** to handle thousands of artworks
- **Provide fast recommendations** through precomputed similarity matrices

## 🚀 Features

- **Content-Based Filtering**: Uses TF-IDF and cosine similarity for accurate recommendations
- **Multiple Query Methods**: Search by artwork ID or title
- **RESTful API**: FastAPI-powered endpoints for easy integration
- **Scalable Architecture**: Optimized for large datasets with sparse matrix operations
- **Comprehensive Preprocessing**: Handles duplicates and missing values
- **Smart Text Weighting**: Titles are weighted more heavily in similarity calculations
- **Model Persistence**: Save and load trained models for faster startup

## 📁 Project Structure

```
artvio/
├── data/
│   └── artworks.csv              # Sample artwork dataset
├── models/
│   └── recommendation_engine.pkl # Trained model (generated)
├── recommendation_engine.py       # Core recommendation logic
├── api.py                        # FastAPI application
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or download the project**
   ```bash
   cd artvio
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset

The system uses a CSV file (`data/artworks.csv`) with the following columns:

- **artwork_id**: Unique identifier for each artwork
- **title**: Name of the artwork
- **description**: Detailed description of the artwork
- **category**: Type of artwork (Painting, Craft, Textile, Sculpture, etc.)
- **artist**: Name of the artist who created the artwork

The included sample dataset contains 50 diverse artworks showcasing various Indian art forms.

## 🎮 Usage

### Option 1: Using the Recommendation Engine Directly

```python
from recommendation_engine import ArtworkRecommendationEngine

# Initialize and train the engine
engine = ArtworkRecommendationEngine(data_path="data/artworks.csv")
engine.train(precompute_similarity=True)

# Get recommendations by title
recommendations = engine.get_recommendations_by_title("Village Landscape", top_n=5)
print(recommendations)

# Get recommendations by artwork ID
recommendations = engine.get_recommendations_by_id(1, top_n=5)
print(recommendations)

# Save the trained model
engine.save_model("models/recommendation_engine.pkl")

# Load a pre-trained model
engine.load_model("models/recommendation_engine.pkl")
```

### Option 2: Using the FastAPI Server

1. **Start the API server**
   ```bash
   python api.py
   ```
   
   The server will start at `http://localhost:8000`

2. **Access the interactive API documentation**
   
   Open your browser and navigate to:
   - Swagger UI: `http://localhost:8000/docs`
   - ReDoc: `http://localhost:8000/redoc`

3. **Make API requests**

   **Get recommendations by artwork ID:**
   ```bash
   curl http://localhost:8000/recommendations/1?limit=5
   ```
   
   **Get recommendations by title:**
   ```bash
   curl http://localhost:8000/recommendations/title/Village%20Landscape?limit=5
   ```
   
   **List all artworks:**
   ```bash
   curl http://localhost:8000/artworks?limit=20
   ```
   
   **Get artwork details:**
   ```bash
   curl http://localhost:8000/artworks/1
   ```
   
   **Filter by category:**
   ```bash
   curl http://localhost:8000/artworks?category=Painting&limit=10
   ```

## 🔌 API Endpoints

### Core Recommendation Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/recommendations/{artwork_id}` | Get recommendations based on artwork ID |
| GET | `/recommendations/title/{title}` | Get recommendations based on artwork title |

### Utility Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check and service info |
| GET | `/health` | Service health status |
| GET | `/artworks` | List artworks with filtering |
| GET | `/artworks/{artwork_id}` | Get specific artwork details |
| GET | `/categories` | List all categories |
| GET | `/artists` | List all artists |

### Example API Response

```json
{
  "query_artwork_id": 1,
  "query_artwork_title": "Village Landscape",
  "recommendations": [
    {
      "artwork_id": 2,
      "title": "Sunset Village",
      "category": "Painting",
      "artist": "Priya Singh",
      "similarity_score": 0.4523
    },
    {
      "artwork_id": 3,
      "title": "Rural Morning Painting",
      "category": "Painting",
      "artist": "Amit Sharma",
      "similarity_score": 0.3891
    }
  ],
  "total_recommendations": 5
}
```

## 🧮 How It Works

### 1. Data Preprocessing
- Removes duplicate artworks
- Handles missing values by filling with empty strings
- Combines title, description, category, and artist into a single feature
- Weights title more heavily (appears 3x) for better relevance

### 2. TF-IDF Vectorization
- Converts text features into numerical vectors
- Uses both unigrams and bigrams (1-2 word phrases)
- Removes common English stop words
- Limits vocabulary to 5000 most important features for scalability

### 3. Similarity Calculation
- Computes cosine similarity between artwork vectors
- Similarity scores range from 0 (completely different) to 1 (identical)
- Uses sparse matrix operations for memory efficiency

### 4. Recommendation Generation
- Sorts artworks by similarity score
- Excludes the queried artwork itself
- Returns top N most similar artworks

## ⚡ Performance Optimization

The system includes several optimizations for scalability:

1. **Sparse Matrix Operations**: TF-IDF matrices are stored as sparse matrices to reduce memory usage
2. **Vocabulary Limiting**: Maximum 5000 features prevents memory explosion on large datasets
3. **Precomputed Similarity**: Optional precomputation for faster queries (can be disabled for very large datasets)
4. **On-Demand Computation**: Alternative method that computes similarities on-the-fly for better memory efficiency
5. **Model Persistence**: Save/load trained models to avoid retraining on every startup

### Scaling Recommendations

For datasets with >10,000 artworks, consider:

- Using `train(precompute_similarity=False)` to save memory
- Using `get_recommendations_on_demand()` instead of precomputed matrix
- Implementing approximate nearest neighbors (ANN) algorithms for even faster searches

## 🔧 Customization

### Adjust TF-IDF Parameters

```python
engine.build_tfidf_matrix(
    max_features=10000,  # Increase vocabulary size
    min_df=2,            # Ignore words appearing in < 2 documents
    max_df=0.7           # Ignore words appearing in > 70% of documents
)
```

### Change Feature Weighting

Edit the `combined_features` creation in `recommendation_engine.py` to adjust how different fields are weighted:

```python
self.df['combined_features'] = (
    self.df['title'] + ' ' +      # Add more repetitions to increase weight
    self.df['description'] + ' ' + 
    self.df['category'] + ' '
)
```

## 📈 Testing with Sample Data

The included dataset contains 50 artworks. Try these examples:

```python
# Landscape paintings
engine.get_recommendations_by_title("Village Landscape")

# Mountain scenery
engine.get_recommendations_by_id(7)  # Mountain Valley Vista

# Abstract art
engine.get_recommendations_by_title("Abstract")

# Crafts
engine.get_recommendations_by_id(10)  # Terracotta Garden Planter
```

## 🐛 Troubleshooting

**Issue**: `ModuleNotFoundError`
- **Solution**: Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue**: `FileNotFoundError: data/artworks.csv`
- **Solution**: Ensure you're running from the project root directory

**Issue**: API returns 503 Service Unavailable
- **Solution**: Wait for the model to finish training on startup (check console logs)

**Issue**: Out of memory with large datasets
- **Solution**: Use `train(precompute_similarity=False)` and `get_recommendations_on_demand()`

## 🚀 Production Deployment

For production use:

1. **Set specific CORS origins** in `api.py`:
   ```python
   allow_origins=["https://yourdomain.com"]
   ```

2. **Use a production ASGI server**:
   ```bash
   pip install gunicorn
   gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
   ```

3. **Add authentication** for secure access

4. **Implement caching** for frequently requested recommendations

5. **Monitor performance** and adjust parameters based on usage patterns

## 📝 Future Enhancements

- Add collaborative filtering based on user interactions
- Include image analysis using computer vision
- Implement A/B testing framework
- Add user feedback loop to improve recommendations
- Support for multi-language artworks
- Real-time model updates as new artworks are added

## 📄 License

This project is provided as-is for educational and commercial use.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add more artwork data
- Improve the recommendation algorithm
- Enhance the API endpoints
- Optimize performance

## 📞 Support

For questions or issues, please check the API documentation at `/docs` when running the server.

---

**Built with ❤️ for the artisan community**
