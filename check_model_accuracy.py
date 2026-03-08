"""
Check Fraud Detection Model Accuracy
Tests the trained model and shows detailed accuracy metrics
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
from pathlib import Path
import json
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

from fraud_detection_model import ArtworkFraudDetector, get_image_transforms
from fraud_detection_dataset import ArtworkDataset

def load_trained_model(model_path='models/fraud_detector_resnet50_best.pth', model_name='resnet50'):
    """Load the trained fraud detection model"""
    print(f"📥 Loading model from: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("💡 Make sure training has completed and the model was saved.")
        return None, None
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Create model
    model = ArtworkFraudDetector(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully!")
    print(f"   Epoch: {checkpoint['epoch']}")
    print(f"   Best Validation Accuracy: {checkpoint['best_val_accuracy']:.2%}")
    
    return model, checkpoint

def evaluate_model(model, test_loader, device='cpu'):
    """Evaluate model on test dataset"""
    model.to(device)
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    print("\n🔍 Evaluating model on validation set...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   Processed {(batch_idx + 1) * test_loader.batch_size} images...")
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)

def show_detailed_metrics(predictions, labels, class_names=['Real Artwork', 'AI Generated']):
    """Display detailed accuracy metrics"""
    print("\n" + "="*70)
    print("DETAILED ACCURACY METRICS")
    print("="*70)
    
    # Overall accuracy
    accuracy = (predictions == labels).mean()
    print(f"\n📊 Overall Accuracy: {accuracy:.2%}")
    
    # Confusion Matrix
    cm = confusion_matrix(labels, predictions)
    print(f"\n📈 Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                    Real    AI-Gen")
    print(f"Actual  Real      {cm[0][0]:6d}  {cm[0][1]:6d}")
    print(f"        AI-Gen    {cm[1][0]:6d}  {cm[1][1]:6d}")
    
    # Classification Report
    print(f"\n📋 Classification Report:")
    print(classification_report(labels, predictions, target_names=class_names, digits=4))
    
    # Per-class accuracy
    print(f"\n🎯 Per-Class Accuracy:")
    for i, class_name in enumerate(class_names):
        class_mask = labels == i
        class_accuracy = (predictions[class_mask] == labels[class_mask]).mean()
        print(f"   {class_name}: {class_accuracy:.2%}")
    
    # False positives and negatives
    false_positives = ((labels == 0) & (predictions == 1)).sum()
    false_negatives = ((labels == 1) & (predictions == 0)).sum()
    
    print(f"\n⚠️  Error Analysis:")
    print(f"   False Positives (Real marked as AI): {false_positives}")
    print(f"   False Negatives (AI marked as Real): {false_negatives}")
    
    # Calculate precision/recall for AI detection
    tp = ((labels == 1) & (predictions == 1)).sum()
    fp = ((labels == 0) & (predictions == 1)).sum()
    fn = ((labels == 1) & (predictions == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n🎯 AI Detection Performance:")
    print(f"   Precision: {precision:.2%} (of images flagged as AI, how many were actually AI)")
    print(f"   Recall: {recall:.2%} (of all AI images, how many were detected)")
    print(f"   F1-Score: {f1:.4f}")
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist(),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives)
    }

def check_training_logs():
    """Check if training log file exists and show summary"""
    log_file = 'models/training_log.json'
    
    if os.path.exists(log_file):
        print("\n📖 Training History:")
        with open(log_file, 'r') as f:
            logs = json.load(f)
        
        print(f"   Total Epochs: {len(logs)}")
        print(f"   Best Epoch: {logs[-1].get('epoch', 'N/A')}")
        print(f"   Final Train Accuracy: {logs[-1].get('train_accuracy', 0):.2%}")
        print(f"   Final Val Accuracy: {logs[-1].get('val_accuracy', 0):.2%}")

def main():
    """Main function"""
    print("╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║              FRAUD DETECTION MODEL - ACCURACY CHECK                          ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝\n")
    
    # Configuration
    MODEL_PATH = 'models/fraud_detector_resnet50_best.pth'
    DATASET_DIR = 'fraud_detection_dataset'
    BATCH_SIZE = 32
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at: {MODEL_PATH}")
        print("\n💡 Training may still be in progress or hasn't started yet.")
        print("   Wait for training to complete, then run this script again.")
        
        # Check if training is running
        if os.path.exists('models'):
            models = list(Path('models').glob('*.pth'))
            if models:
                print(f"\n📁 Found {len(models)} model file(s) in models/ folder:")
                for model_file in models:
                    size_mb = model_file.stat().st_size / (1024 * 1024)
                    print(f"   - {model_file.name} ({size_mb:.1f} MB)")
            else:
                print("\n📁 No model files found in models/ folder yet.")
        
        return
    
    # Load model
    model, checkpoint = load_trained_model(MODEL_PATH)
    if model is None:
        return
    
    # Check training logs
    check_training_logs()
    
    # Load validation dataset
    print(f"\n📦 Loading validation dataset from: {DATASET_DIR}/val")
    
    val_dataset = ArtworkDataset(
        root_dir=os.path.join(DATASET_DIR, 'val'),
        transform=get_image_transforms(train=False)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    
    print(f"   ✅ Loaded {len(val_dataset)} validation images")
    print(f"   Classes: {val_dataset.class_mapping}")
    
    # Evaluate model
    predictions, labels, probabilities = evaluate_model(model, val_loader)
    
    # Show metrics
    metrics = show_detailed_metrics(predictions, labels)
    
    # Save results
    results_file = 'models/accuracy_results.json'
    with open(results_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n💾 Results saved to: {results_file}")
    
    print("\n" + "="*70)
    print("✅ ACCURACY CHECK COMPLETE!")
    print("="*70)
    print(f"\n🎯 Summary:")
    print(f"   Model Accuracy: {metrics['accuracy']:.2%}")
    print(f"   AI Detection Rate: {metrics['recall']:.2%}")
    print(f"   False Positive Rate: {metrics['false_positives']/len(labels):.2%}")
    print("\n💡 Next Steps:")
    print("   1. If accuracy is good (>90%), deploy the API: python fraud_detection_api.py")
    print("   2. If accuracy is low (<80%), consider training longer or getting more data")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
