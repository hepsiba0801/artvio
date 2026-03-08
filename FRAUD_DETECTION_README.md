# Fraud Detection System Documentation

## 🛡️ Overview

The Fraud Detection System is an AI-powered solution for detecting AI-generated artwork uploads in the artisan marketplace. It uses deep learning (transfer learning with ResNet/EfficientNet) to classify images as either genuine handmade artwork or AI-generated content.

## 🎯 Purpose

**Problem**: Artisans create genuine handmade artwork, but fraudsters could upload AI-generated images (from DALL-E, Midjourney, Stable Diffusion, etc.) pretending they are handmade.

**Solution**: Automatically detect and flag AI-generated uploads to maintain marketplace authenticity and trust.

## 🏗️ Architecture

### Model
- **Base**: Pre-trained ResNet50/EfficientNet (ImageNet weights)
- **Type**: Binary classification (Real vs AI-Generated)
- **Input**: 224x224 RGB images
- **Output**: Probability scores for each class
- **Technique**: Transfer learning with fine-tuning

### Components

```
fraud_detection_model.py       # Model architecture
fraud_detection_dataset.py     # Dataset loading and preprocessing  
train_fraud_detector.py        # Training script
fraud_detection_inference.py   # Inference/prediction module
fraud_detection_api.py         # FastAPI endpoints
test_fraud_detection.py        # Testing utilities
```

## 📊 Dataset Requirements

### Structure
```
fraud_detection_dataset/
├── train/
│   ├── real_art/           # Real artwork images
│   └── ai_generated/       # AI-generated images
└── val/
    ├── real_art/
    └── ai_generated/
```

### Guidelines
- **Minimum**: 500+ images per class
- **Recommended**: 1000+ images per class
- **Balance**: Similar number of images in each class
- **Quality**: High-resolution images (512x512 or larger)
- **Diversity**: Include various styles, subjects, and AI tools

### How to Get AI-Generated Images
1. Use AI image generators: DALL-E, Midjourney, Stable Diffusion
2. Download from AI art galleries  
3. Generate synthetic samples using different prompts
4. Mix different AI tools for better generalization

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

**Option A: Manual Setup**
```bash
# Create folders
mkdir -p fraud_detection_dataset/train/real_art
mkdir -p fraud_detection_dataset/train/ai_generated
mkdir -p fraud_detection_dataset/val/real_art
mkdir -p fraud_detection_dataset/val/ai_generated

# Copy images to appropriate folders
```

**Option B: Automated Preparation**
```python
from fraud_detection_dataset import prepare_dataset_structure

prepare_dataset_structure(
    source_real_dir="C:/path/to/real/artwork",
    source_ai_dir="C:/path/to/ai/generated",
    target_dir="fraud_detection_dataset",
    train_split=0.8,
    max_images_per_class=1000
)
```

### 3. Train the Model

```bash
python train_fraud_detector.py
```

**Training Configuration** (in script):
```python
CONFIG = {
    'model_name': 'resnet50',       # or 'efficientnet_b0'
    'batch_size': 32,
    'num_epochs': 20,
    'learning_rate': 0.001,
    'image_size': 224,
    'early_stopping_patience': 7
}
```

**Training Process**:
- Loads and preprocesses dataset
- Trains with data augmentation
- Validates after each epoch
- Saves best model (highest validation accuracy)
- Generates training curves and metrics

**Expected Training Time**:
- GPU: 1-3 hours (depending on dataset size)
- CPU: 8-24 hours (not recommended)

### 4. Test Inference

```python
from fraud_detection_inference import analyze_image

result = analyze_image(
    image_path='test_image.jpg',
    model_path='models/fraud_detector_resnet50_best.pth',
    threshold=0.6
)
```

**Output**:
```
🎯 Prediction: AI_GENERATED
📊 Confidence: 0.89
📈 Probabilities:
   Real Artwork: 0.11
   AI-Generated: 0.89
⚠️ Fraudulent: YES
```

### 5. Deploy API

```bash
python fraud_detection_api.py
```

Server runs at: `http://localhost:8001`

## 🔌 API Endpoints

### 1. Detect Fraud (Upload)
```http
POST /detect-fraud
Content-Type: multipart/form-data

file: <image file>
threshold: <optional, 0.0-1.0>
```

**Response**:
```json
{
  "prediction": "ai_generated",
  "confidence": 0.89,
  "probabilities": {
    "real_artwork": 0.11,
    "ai_generated": 0.89
  },
  "is_fraudulent": true,
  "threshold": 0.6,
  "message": "⚠️ WARNING: This artwork appears to be AI-generated..."
}
```

**Example (curl)**:
```bash
curl -X POST "http://localhost:8001/detect-fraud" \
  -F "file=@artwork.jpg"
```

**Example (Python)**:
```python
import requests

with open('artwork.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8001/detect-fraud',
        files={'file': f}
    )
    result = response.json()
    print(result)
```

### 2. Detect Fraud (URL)
```http
POST /detect-fraud-url
Content-Type: application/x-www-form-urlencoded

image_url: <url>
threshold: <optional>
```

### 3. Get Status
```http
GET /status
```

**Response**:
```json
{
  "status": "operational",
  "model_loaded": true,
  "model_path": "models/fraud_detector_resnet50_best.pth",
  "threshold": 0.6,
  "device": "cuda"
}
```

### 4. Update Threshold
```http
PUT /threshold/0.7
```

## 🎚️ Threshold Configuration

The threshold determines when an image is classified as AI-generated.

**Default**: 0.6 (recommended for production)

**Threshold Effects**:
- **0.5**: Balanced (equal weight to both classes)
- **0.6-0.7**: Conservative (reduces false positives)
- **0.8-0.9**: Very conservative (only flag obvious AI images)
- **0.3-0.4**: Aggressive (catch more AI images, but more false positives)

**Recommendation for Marketplace**:
- Start with **0.6** to minimize false flags on real artwork
- Monitor results and adjust based on accuracy
- Consider **0.7** if false positives are a concern

## 📈 Performance Metrics

### Training Metrics
- **Accuracy**: Overall classification accuracy
- **Precision**: Of flagged images, % that are truly AI-generated
- **Recall**: Of all AI-generated images, % that were caught
- **F1-Score**: Harmonic mean of precision and recall

### Example Results (with good dataset):
```
Validation Accuracy: 94.5%
Precision: 0.93
Recall: 0.96
F1-Score: 0.94
```

## 🔧 Integration Workflow

### Marketplace Upload Flow

```python
# When artisan uploads artwork
async def upload_artwork(image_file):
    # 1. Save temporary file
    temp_path = save_temp_file(image_file)
    
    # 2. Check for fraud
    fraud_result = await detect_fraud(temp_path)
    
    # 3. Decision logic
    if fraud_result['is_fraudulent']:
        if fraud_result['confidence'] > 0.8:
            # High confidence - reject immediately
            return {
                'status': 'rejected',
                'reason': 'AI-generated content detected'
            }
        else:
            # Medium confidence - flag for manual review
            artwork_id = save_artwork(image_file, status='pending_review')
            notify_admin(artwork_id, fraud_result)
            return {
                'status': 'pending_review',
                'reason': 'Flagged for manual verification'
            }
    else:
        # Genuine artwork - approve
        artwork_id = save_artwork(image_file, status='approved')
        return {
            'status': 'approved',
            'artwork_id': artwork_id
        }
```

### Confidence-Based Actions

| Confidence | AI Probability | Action |
|------------|---------------|--------|
| 0.9+ | Very High | Auto-reject |
| 0.7-0.9 | High | Flag for review |
| 0.5-0.7 | Medium | Allow with monitoring |
| <0.5 | Low | Approve |

## 🧪 Testing

### Run Test Suite
```bash
python test_fraud_detection.py
```

**Tests**:
1. Package installation check
2. Model architecture test
3. Dataset utilities test
4. Inference module test
5. Workflow demonstration

### Manual Testing
```python
from fraud_detection_inference import batch_analyze_directory

# Test on a folder of images
results = batch_analyze_directory(
    directory='test_images/',
    model_path='models/fraud_detector_resnet50_best.pth',
    threshold=0.6
)
```

## 🔍 Troubleshooting

### Common Issues

**1. Model not loading**
```
Error: Model file not found
```
**Solution**: Train the model first using `python train_fraud_detector.py`

**2. CUDA out of memory**
```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce batch_size in training config (e.g., from 32 to 16)

**3. Poor accuracy**
```
Validation accuracy < 70%
```
**Solutions**:
- Increase dataset size (need more images)
- Check dataset quality (correct labels)
- Ensure balanced classes
- Try different model (efficientnet_b3)
- Train for more epochs

**4. Too many false positives**
```
Real artwork flagged as AI-generated
```
**Solutions**:
- Increase threshold (0.7 or 0.8)
- Add more diverse real artwork examples
- Retrain with better dataset

## 💡 Best Practices

### Dataset
✅ Use balanced classes (equal samples)
✅ Include diverse artwork styles
✅ Mix different AI generation tools
✅ High-quality images (512x512+)
✅ Regularly update with new examples

### Training
✅ Start with transfer learning (pretrained=True)
✅ Use data augmentation
✅ Monitor validation metrics
✅ Save checkpoints regularly
✅ Use early stopping

### Deployment
✅ Set appropriate threshold (0.6-0.7)
✅ Log all predictions for monitoring
✅ Implement manual review for edge cases
✅ Periodically retrain with new data
✅ A/B test threshold values

### Production
✅ Load model once at startup
✅ Use GPU if available
✅ Implement rate limiting
✅ Add request validation
✅ Monitor performance metrics
✅ Have fallback for model failures

## 📝 Model Files

After training, you'll have:

```
models/
├── fraud_detector_resnet50_best.pth      # Best model checkpoint
├── fraud_detector_resnet50_final.pth     # Final epoch model
├── fraud_detector_resnet50_history.json  # Training metrics
└── fraud_detector_resnet50_training_curves.png  # Plots
```

**Model Checkpoint Contains**:
- Model architecture state
- Trained weights
- Optimizer state
- Training metrics
- Configuration

## 🚀 Advanced Usage

### Custom Model
```python
from fraud_detection_model import ArtworkFraudDetector

# Use EfficientNet instead of ResNet
model = ArtworkFraudDetector(
    model_name='efficientnet_b3',
    pretrained=True,
    freeze_base=True
)
```

### Fine-tuning
```python
# After initial training, unfreeze and fine-tune
model.unfreeze_base_layers()

# Train with lower learning rate
trainer = FraudDetectionTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    learning_rate=0.0001  # Lower LR for fine-tuning
)
```

### Batch Processing
```python
from fraud_detection_inference import FraudDetector

detector = FraudDetector(model_path='models/fraud_detector_resnet50_best.pth')

# Process multiple images
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = detector.predict_batch(images)
```

## 📊 Monitoring & Maintenance

### Track These Metrics
- Fraud detection rate (% of uploads flagged)
- False positive rate (real art flagged as AI)
- Confidence score distribution
- Processing time per image
-Manual review outcomes

### When to Retrain
- New AI generation tools emerge
- False positive/negative rate increases
- Dataset grows significantly
- Model accuracy degrades
- Every 3-6 months (recommended)

## 🔐 Security Considerations

- Validate file types before processing
- Limit file sizes (max 10MB recommended)
- Implement rate limiting
- Sanitize filenames
- Don't expose model internals
- Log predictions for auditing
- Secure API with authentication

## 📚 References

- **PyTorch**: https://pytorch.org/
- **Transfer Learning**: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- **ResNet**: https://arxiv.org/abs/1512.03385
- **EfficientNet**: https://arxiv.org/abs/1905.11946

---

**Developed for Artisan Marketplace Platform**
**Ensuring Authenticity and Trust** 🎨🛡️
