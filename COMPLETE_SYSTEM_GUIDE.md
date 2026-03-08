# Artisan Marketplace - Complete System Guide

## 🎨 System Overview

This platform provides two major features:
1. **Content-Based Recommendation System** - Suggests similar artworks to users
2. **Fraud Detection System** - Detects AI-generated artwork uploads

## 📁 Project Structure

```
artvio/
├── data/
│   └── artworks.csv                        # Artwork metadata
│
├── models/                                  # Saved models
│   ├── recommendation_engine.pkl           # Recommendation model
│   └── fraud_detector_resnet50_best.pth   # Fraud detection model
│
├── fraud_detection_dataset/                # Training dataset
│   ├── train/
│   │   ├── real_art/
│   │   └── ai_generated/
│   └── val/
│       ├── real_art/
│       └── ai_generated/
│
├── Recommendation System Files:
│   ├── recommendation_engine.py            # Core recommendation logic
│   ├── api.py                             # Recommendation API (port 8000)
│   ├── test_recommendation.py             # Test recommendation system
│   └── create_dataset_from_images.py      # Create artwork dataset from images
│
├── Fraud Detection Files:
│   ├── fraud_detection_model.py           # Model architecture
│   ├── fraud_detection_dataset.py         # Dataset utilities
│   ├── train_fraud_detector.py            # Training script
│   ├── fraud_detection_inference.py       # Inference module
│   ├── fraud_detection_api.py             # Fraud detection API (port 8001)
│   └── test_fraud_detection.py            # Test fraud detection
│
├── Documentation:
│   ├── README.md                          # Recommendation system docs
│   ├── FRAUD_DETECTION_README.md          # Fraud detection docs
│   └── QUICKSTART.md                      # Quick start guide
│
└── requirements.txt                        # Python dependencies
```

## 🚀 Installation

### Step 1: Install Dependencies

```powershell
pip install -r requirements.txt
```

**Key Packages**:
- pandas, numpy, scikit-learn (Recommendation)
- torch, torchvision, pillow (Fraud Detection)
- fastapi, uvicorn (API Server)
- matplotlib (Visualization)

---

## 🎯 PART 1: Recommendation System

### Quick Start

**1. Test the Recommendation System**
```powershell
python test_recommendation.py
```

**2. Start the Recommendation API**
```powershell
python api.py
```
- Server runs at: `http://localhost:8000`
- Interactive docs: `http://localhost:8000/docs`

**3. Try API Endpoints**
```powershell
# Get recommendations for artwork ID 1
curl http://localhost:8000/recommendations/1?limit=5

# List all categories
curl http://localhost:8000/categories

# Filter by category
curl "http://localhost:8000/artworks?category=Abstract%20art&limit=10"
```

### Features
✅ Content-based filtering using TF-IDF
✅ 7,294 artworks across 30 art styles
✅ High accuracy similarity matching
✅ RESTful API endpoints
✅ Fast recommendations with precomputed similarities

---

## 🛡️ PART 2: Fraud Detection System

### Overview
Detects AI-generated artwork to maintain marketplace authenticity.

### Step-by-Step Setup

#### Step 1: Prepare Dataset

**You need TWO types of images:**
1. **Real Artwork** - Already have 7,294 images! ✅
2. **AI-Generated Images** - Need to collect

**Where to get AI-generated images:**
- Generate using DALL-E, Midjourney, or Stable Diffusion
- Download from AI art galleries
- Use various prompts and styles

**Automated Dataset Preparation:**
```python
from fraud_detection_dataset import prepare_dataset_structure

prepare_dataset_structure(
    source_real_dir=r"C:\Users\hepsiba preetha\Downloads\Artwork\Artwork",
    source_ai_dir=r"C:\Users\hepsiba preetha\Downloads\ai_generated_artwork",
    target_dir="fraud_detection_dataset",
    train_split=0.8,
    max_images_per_class=1000
)
```

#### Step 2: Train the Model

```powershell
python train_fraud_detector.py
```

**Training Configuration** (edit in script):
```python
CONFIG = {
    'model_name': 'resnet50',
    'batch_size': 32,          # Reduce to 16 if out of memory
    'num_epochs': 20,
    'learning_rate': 0.001
}
```

**Expected Output:**
```
Training...
Epoch [1/20]
   Training   - Loss: 0.4523 | Acc: 0.7845 | F1: 0.7612
   Validation - Loss: 0.3891 | Acc: 0.8234 | F1: 0.8156
   ✅ New best model saved!

...

Best validation accuracy: 0.9456
Model saved to models/fraud_detector_resnet50_best.pth
```

#### Step 3: Test Inference

```python
from fraud_detection_inference import analyze_image

result = analyze_image(
    image_path='test_image.jpg',
    model_path='models/fraud_detector_resnet50_best.pth',
    threshold=0.6
)
```

**Output:**
```
🎯 Prediction: REAL_ARTWORK
📊 Confidence: 0.89
📈 Probabilities:
   Real Artwork: 0.89
   AI-Generated: 0.11
⚠️ Fraudulent: NO
```

#### Step 4: Start Fraud Detection API

```powershell
python fraud_detection_api.py
```
- Server runs at: `http://localhost:8001`
- Interactive docs: `http://localhost:8001/fraud-detection/docs`

#### Step 5: Test API

**Upload Image for Detection:**
```powershell
curl -X POST "http://localhost:8001/detect-fraud" \
  -F "file=@artwork.jpg"
```

**Response:**
```json
{
  "prediction": "real_artwork",
  "confidence": 0.89,
  "probabilities": {
    "real_artwork": 0.89,
    "ai_generated": 0.11
  },
  "is_fraudulent": false,
  "threshold": 0.6,
  "message": "✅ This artwork appears to be genuine..."
}
```

---

## 🔄 Integrated Workflow

### When Artisan Uploads Artwork

```python
async def handle_artwork_upload(image_file):
    # 1. Check for fraud
    fraud_check = await check_fraud(image_file)
    
    if fraud_check['is_fraudulent']:
        if fraud_check['confidence'] > 0.85:
            return {'status': 'rejected', 'reason': 'AI-generated detected'}
        else:
            return {'status': 'pending_review', 'reason': 'Flagged for review'}
    
    # 2. Save artwork
    artwork_id = save_artwork(image_file)
    
    # 3. Generate metadata for recommendations
    metadata = extract_metadata(image_file)
    update_recommendation_dataset(artwork_id, metadata)
    
    # 4. Retrain recommendation model (periodic)  
    if should_retrain():
        retrain_recommendation_engine()
    
    return {'status': 'approved', 'artwork_id': artwork_id}
```

### When Buyer Browses Artworks

```python
async def get_artwork_page(artwork_id):
    # 1. Get artwork details
    artwork = get_artwork_details(artwork_id)
    
    # 2. Get similar recommendations
    recommendations = get_recommendations(artwork_id, limit=5)
    
    return {
        'artwork': artwork,
        'similar_artworks': recommendations
    }
```

---

## 📊 Performance Expectations

### Recommendation System
- **Dataset**: 7,294 artworks
- **Categories**: 30 art styles
- **Similarity Scores**: 0.41-0.44 (strong matches)
- **API Response Time**: <100ms
- **Accuracy**: High (same-category recommendations)

### Fraud Detection (with good training)
- **Accuracy**: 90-95%
- **Precision**: 0.90-0.95
- **Recall**: 0.90-0.95
- **Inference Time**: 50-200ms per image
- **False Positive Rate**: 5-10%

---

## 🎚️ Configuration

### Recommendation System Threshold
Not applicable - uses similarity scoring

### Fraud Detection Threshold
- **Default**: 0.6
- **Conservative** (fewer false flags): 0.7-0.8
- **Aggressive** (catch more AI): 0.4-0.5

**Update threshold via API:**
```powershell
curl -X PUT "http://localhost:8001/threshold/0.7"
```

---

## 🧪 Testing

### Test Everything

```powershell
# Test recommendation system
python test_recommendation.py

# Test fraud detection
python test_fraud_detection.py
```

### Test APIs

**Terminal 1: Start Recommendation API**
```powershell
python api.py
```

**Terminal 2: Start Fraud Detection API**
```powershell
python fraud_detection_api.py
```

**Terminal 3: Test Endpoints**
```powershell
# Test recommendations
curl http://localhost:8000/recommendations/1

# Test fraud detection
curl -X POST "http://localhost:8001/detect-fraud" -F "file=@test.jpg"
```

---

## 📝 Common Tasks

### Add New Artworks to Recommendation System

```python
# 1. Add images to artwork folder
# 2. Regenerate dataset
python create_dataset_from_images.py

# 3. Retrain recommendation engine
python test_recommendation.py  # This trains and saves the model
```

### Improve Fraud Detection

```python
# 1. Collect more training images (real + AI-generated)
# 2. Prepare dataset
from fraud_detection_dataset import prepare_dataset_structure
prepare_dataset_structure(...)

# 3. Retrain model
python train_fraud_detector.py
```

### Monitor System Performance

```python
# Log all fraud detections
# Track false positives/negatives
# Periodically review flagged items
# Retrain models every 3-6 months
```

---

## ⚠️ Important Notes

### Before Production

✅ **Recommendation System**: Ready to deploy! (Already trained)

⚠️ **Fraud Detection System**: Requires training first!
- Need to collect AI-generated images
- Need to train the model
- Need to validate accuracy
- Need to test thoroughly

### Dataset Requirements

**Fraud Detection Minimum**:
- 500+ real artwork images ✅ (You have 7,294!)
- 500+ AI-generated images ❌ (Need to collect)

**Recommended**:
- 1000+ images per class
- Balanced dataset
- High quality images
- Diverse examples

---

## 🐛 Troubleshooting

### Issue: Can't import torch
```powershell
pip install torch torchvision
```

### Issue: CUDA out of memory
Edit `train_fraud_detector.py`:
```python
'batch_size': 16,  # Reduce from 32
```

### Issue: Poor fraud detection accuracy
- Collect more training images
- Ensure correct labeling
- Balance dataset
- Try different threshold

### Issue: Recommendation API not starting
- Check if port 8000 is available
- Ensure model is trained and saved

---

## 📚 Documentation

- **Recommendation System**: See [README.md](README.md)
- **Fraud Detection**: See [FRAUD_DETECTION_README.md](FRAUD_DETECTION_README.md)
- **Quick Start**: See [QUICKSTART.md](QUICKSTART.md)

---

## 🎯 Next Steps

1. ✅ **Recommendation System is READY!**
   - Start API: `python api.py`
   - Test at: http://localhost:8000/docs

2. ⚠️ **Fraud Detection Needs Setup:**
   - Collect AI-generated images
   - Prepare dataset
   - Train model
   - Deploy API

3. 🚀 **Integration:**
   - Connect both APIs to your frontend
   - Implement upload workflow
   - Add monitoring and logging
   - Set up periodic retraining

---

**Platform Status:**
- ✅ Recommendation System: Operational (7,294 artworks)
- ⚠️ Fraud Detection: Requires training (dataset collection needed)

**Ready to ensure marketplace authenticity and enhance user discovery!** 🎨🛡️
