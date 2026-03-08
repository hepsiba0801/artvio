# Quick Start Guide - Artisan Marketplace Recommendation System

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Test the System
```bash
python test_recommendation.py
```

This will:
- Load the artwork dataset
- Train the recommendation model
- Run several test cases
- Save the trained model
- Verify everything works correctly

### Step 3: Start the API Server
```bash
python api.py
```

The API will be available at: `http://localhost:8000`

## 📖 Interactive Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🎯 Quick API Examples

### Get Recommendations by Artwork ID
```bash
# Get recommendations for artwork ID 1
curl http://localhost:8000/recommendations/1?limit=5
```

### Get Recommendations by Title
```bash
# Get recommendations for "Village Landscape"
curl "http://localhost:8000/recommendations/title/Village%20Landscape?limit=5"
```

### List All Artworks
```bash
curl http://localhost:8000/artworks?limit=10
```

### Get Artwork Details
```bash
curl http://localhost:8000/artworks/1
```

### Filter by Category
```bash
curl "http://localhost:8000/artworks?category=Painting&limit=10"
```

### Get All Categories
```bash
curl http://localhost:8000/categories
```

### Get All Artists
```bash
curl http://localhost:8000/artists
```

## 🐍 Python Usage Example

```python
from recommendation_engine import ArtworkRecommendationEngine

# Initialize and train
engine = ArtworkRecommendationEngine(data_path="data/artworks.csv")
engine.train()

# Get recommendations by title
recs = engine.get_recommendations_by_title("Village Landscape", top_n=5)
print(recs)

# Get recommendations by ID
recs = engine.get_recommendations_by_id(1, top_n=5)
print(recs)
```

## 📊 Sample Output

When you run the test script, you'll see output like:

```
Recommended artworks:
1. Sunset Village
   Artist: Priya Singh | Category: Painting
   Similarity Score: 0.4523

2. Rural Morning Painting
   Artist: Amit Sharma | Category: Painting
   Similarity Score: 0.3891
```

## 🔧 Troubleshooting

**Problem**: Cannot find module 'pandas'
**Solution**: Run `pip install -r requirements.txt`

**Problem**: File not found error
**Solution**: Make sure you're in the project root directory

**Problem**: Port 8000 already in use
**Solution**: Change the port in `api.py` or stop the other service using port 8000

## 💡 Next Steps

1. Explore the API documentation at `/docs`
2. Try different queries and filters
3. Integrate the API with your frontend application
4. Add your own artwork data to `data/artworks.csv`
5. Customize the recommendation parameters in `recommendation_engine.py`

## 📚 Full Documentation

For complete documentation, see [README.md](README.md)

---

**Happy recommending! 🎨**
