"""
Test and Demo Script for Fraud Detection System
Demonstrates the complete workflow without requiring trained model
"""

import os
import sys
from pathlib import Path


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def check_installation():
    """Check if required packages are installed"""
    print_section("1. CHECKING INSTALLATION")
    
    required_packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'fastapi': 'FastAPI',
        'uvicorn': 'Uvicorn'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name}: Installed")
        except ImportError:
            print(f"❌ {name}: NOT installed")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("   Install with: pip install torch torchvision pillow numpy matplotlib fastapi uvicorn")
        return False
    else:
        print("\n✅ All required packages are installed!")
        return True


def test_model_architecture():
    """Test the fraud detection model"""
    print_section("2. TESTING MODEL ARCHITECTURE")
    
    try:
        from fraud_detection_model import ArtworkFraudDetector, get_image_transforms
        import torch
        
        print("\n📦 Creating ResNet50 model...")
        model = ArtworkFraudDetector(model_name='resnet50', pretrained=False)
        
        print(f"✅ Model created successfully!")
        print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        # Test forward pass
        print("\n🧪 Testing forward pass...")
        dummy_input = torch.randn(1, 3, 224, 224)
        output = model(dummy_input)
        probabilities = model.predict_proba(dummy_input)
        
        print(f"✅ Forward pass successful!")
        print(f"   Output shape: {output.shape}")
        print(f"   Sample probabilities: Real={probabilities[0, 0]:.4f}, AI-Gen={probabilities[0, 1]:.4f}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_data_loading():
    """Test dataset loading capabilities"""
    print_section("3. TESTING DATASET UTILITIES")
    
    try:
        from fraud_detection_dataset import ArtworkDataset, prepare_dataset_structure
        
        print("\n✅ Dataset utilities imported successfully!")
        print("\nDataset preparation workflow:")
        print("  1. Organize real artwork images in: fraud_detection_dataset/train/real_art/")
        print("  2. Organize AI-generated images in: fraud_detection_dataset/train/ai_generated/")
        print("  3. Run: python -c \"from fraud_detection_dataset import prepare_dataset_structure; prepare_dataset_structure(...)\"")
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_inference():
    """Test inference capabilities"""
    print_section("4. TESTING INFERENCE MODULE")
    
    try:
        from fraud_detection_inference import FraudDetector
        
        print("\n✅ Inference module imported successfully!")
        
        model_path = "models/fraud_detector_resnet50_best.pth"
        
        if os.path.exists(model_path):
            print(f"✅ Trained model found: {model_path}")
            print("\n   You can now use:")
            print("     detector = FraudDetector(model_path='models/fraud_detector_resnet50_best.pth')")
            print("     result = detector.predict('path/to/image.jpg')")
        else:
            print(f"⚠️  No trained model found at: {model_path}")
            print("   Train the model first using: python train_fraud_detector.py")
        
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def show_workflow():
    """Show the complete workflow"""
    print_section("5. FRAUD DETECTION WORKFLOW")
    
    print("""
📋 STEP-BY-STEP WORKFLOW:

Step 1: Prepare Dataset
------------------------
1. Create folder structure:
   fraud_detection_dataset/
   ├── train/
   │   ├── real_art/        (Add real artwork images here)
   │   └── ai_generated/    (Add AI-generated images here)
   └── val/
       ├── real_art/
       └── ai_generated/

2. Or use the automated preparation:
   python -c "from fraud_detection_dataset import prepare_dataset_structure; \\
   prepare_dataset_structure('path/to/real', 'path/to/ai', 'fraud_detection_dataset')"


Step 2: Train the Model
-----------------------
python train_fraud_detector.py

This will:
- Load and preprocess images
- Train ResNet50 model with transfer learning
- Save best model to models/fraud_detector_resnet50_best.pth
- Generate training curves and metrics


Step 3: Test Inference
----------------------
from fraud_detection_inference import analyze_image

result = analyze_image(
    image_path='test_image.jpg',
    model_path='models/fraud_detector_resnet50_best.pth'
)


Step 4: Deploy API
------------------
python fraud_detection_api.py

Then test with:
curl -X POST "http://localhost:8001/detect-fraud" \\
  -F "file=@artwork.jpg"


Step 5: Integration
-------------------
When artisan uploads artwork:
1. Image sent to /detect-fraud endpoint
2. Model returns prediction and confidence
3. If AI-generated probability > threshold → Flag for review
4. Otherwise → Allow upload
    """)


def show_dataset_info():
    """Show information about dataset requirements"""
    print_section("6. DATASET REQUIREMENTS")
    
    print("""
📊 DATASET GUIDELINES:

Real Artwork Class:
- Photographs of actual paintings, crafts, handmade items
- Various art styles and mediums
- Different lighting conditions and angles
- Minimum recommended: 1000+ images

AI-Generated Class:
- Images created with AI tools (DALL-E, Midjourney, Stable Diffusion, etc.)
- Various styles and subjects
- Mix of different AI models if possible
- Minimum recommended: 1000+ images

Tips for Better Results:
- Balance the dataset (similar number of images per class)
- Include diverse examples in each class
- Use high-quality images (preferably 512x512 or larger)
- Ensure images are correctly labeled
- Split: 80% train, 20% validation

Example Dataset Structure:
fraud_detection_dataset/
├── train/
│   ├── real_art/ (800 images)
│   └── ai_generated/ (800 images)
└── val/
    ├── real_art/ (200 images)
    └── ai_generated/ (200 images)
    """)


def main():
    """Main demo function"""
    print("=" * 70)
    print(" ARTWORK FRAUD DETECTION SYSTEM - TEST & DEMO")
    print("=" * 70)
    
    # Run all tests
    all_passed = True
    
    all_passed &= check_installation()
    all_passed &= test_model_architecture()
    all_passed &= test_data_loading()
    all_passed &= test_inference()
    
    show_workflow()
    show_dataset_info()
    
    # Final summary
    print_section("SUMMARY")
    
    if all_passed:
        print("\n✅ All tests passed!")
        print("\n📚 Next Steps:")
        print("   1. Prepare your dataset (real artwork + AI-generated images)")
        print("   2. Run: python train_fraud_detector.py")
        print("   3. Test inference on sample images")
        print("   4. Deploy the API: python fraud_detection_api.py")
    else:
        print("\n⚠️  Some tests failed. Please install missing dependencies:")
        print("   pip install torch torchvision pillow numpy matplotlib fastapi uvicorn")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
