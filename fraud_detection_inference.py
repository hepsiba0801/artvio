"""
Inference Module for Fraud Detection
Performs predictions on artwork images to detect AI-generated content
"""

import torch
from PIL import Image
import numpy as np
from typing import Dict, Tuple, Union
import os
from pathlib import Path

from fraud_detection_model import ArtworkFraudDetector, get_inference_transform


class FraudDetector:
    """
    Inference wrapper for the fraud detection model
    """
    
    def __init__(self, model_path: str, device: str = None, threshold: float = 0.5):
        """
        Initialize the fraud detector
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on ('cuda' or 'cpu')
            threshold: Threshold for classification (default: 0.5)
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self.model, self.model_info = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        self.threshold = threshold
        
        # Image preprocessing
        self.transform = get_inference_transform(image_size=224)
        
        # Class labels
        self.class_labels = {
            0: 'real_artwork',
            1: 'ai_generated'
        }
        
        print(f"✅ Fraud detector loaded successfully!")
        print(f"   Device: {self.device}")
        print(f"   Model: {self.model_info.get('model_name', 'Unknown')}")
        print(f"   Threshold: {self.threshold}")
    
    def _load_model(self, model_path: str) -> Tuple[ArtworkFraudDetector, Dict]:
        """Load model from checkpoint"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model
        model_name = checkpoint.get('model_name', 'resnet50')
        model = ArtworkFraudDetector(model_name=model_name, pretrained=False)
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Model info
        model_info = {
            'model_name': model_name,
            'epoch': checkpoint.get('epoch', 'Unknown'),
            'metrics': checkpoint.get('metrics', {})
        }
        
        return model, model_info
    
    def preprocess_image(self, image: Union[str, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for inference
        
        Args:
            image: Path to image file or PIL Image object
            
        Returns:
            Preprocessed image tensor
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be a file path or PIL Image")
        
        # Apply transforms
        image_tensor = self.transform(image)
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
    
    def predict(self, image: Union[str, Image.Image]) -> Dict:
        """
        Predict whether an image is real artwork or AI-generated
        
        Args:
            image: Path to image file or PIL Image object
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image)
        image_tensor = image_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
        
        # Get results
        probs = probabilities[0].cpu().numpy()
        real_prob = float(probs[0])
        ai_prob = float(probs[1])
        
        # Determine prediction
        predicted_class = 1 if ai_prob > self.threshold else 0
        prediction_label = self.class_labels[predicted_class]
        confidence = max(real_prob, ai_prob)
        
        return {
            'prediction': prediction_label,
            'confidence': confidence,
            'probabilities': {
                'real_artwork': real_prob,
                'ai_generated': ai_prob
            },
            'is_fraudulent': predicted_class == 1,
            'threshold': self.threshold
        }
    
    def predict_batch(self, images: list) -> list:
        """
        Predict on a batch of images
        
        Args:
            images: List of image paths or PIL Images
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image in images:
            try:
                result = self.predict(image)
                results.append(result)
            except Exception as e:
                results.append({
                    'prediction': 'error',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        return results
    
    def set_threshold(self, threshold: float):
        """
        Update the classification threshold
        
        Args:
            threshold: New threshold value (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        
        self.threshold = threshold
        print(f"✅ Threshold updated to: {threshold}")


def analyze_image(image_path: str, model_path: str, threshold: float = 0.5):
    """
    Convenience function to analyze a single image
    
    Args:
        image_path: Path to the image file
        model_path: Path to the trained model
        threshold: Classification threshold
        
    Returns:
        Prediction results
    """
    detector = FraudDetector(model_path=model_path, threshold=threshold)
    result = detector.predict(image_path)
    
    print("\n" + "=" * 70)
    print("FRAUD DETECTION RESULT")
    print("=" * 70)
    print(f"Image: {Path(image_path).name}")
    print(f"\n🎯 Prediction: {result['prediction'].upper()}")
    print(f"📊 Confidence: {result['confidence']:.2%}")
    print(f"\n📈 Probabilities:")
    print(f"   Real Artwork: {result['probabilities']['real_artwork']:.2%}")
    print(f"   AI-Generated: {result['probabilities']['ai_generated']:.2%}")
    print(f"\n⚠️  Fraudulent: {'YES' if result['is_fraudulent'] else 'NO'}")
    print("=" * 70)
    
    return result


def batch_analyze_directory(directory: str, model_path: str, threshold: float = 0.5):
    """
    Analyze all images in a directory
    
    Args:
        directory: Directory containing images
        model_path: Path to the trained model
        threshold: Classification threshold
        
    Returns:
        List of results
    """
    detector = FraudDetector(model_path=model_path, threshold=threshold)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(directory).glob(f'*{ext}'))
        image_files.extend(Path(directory).glob(f'*{ext.upper()}'))
    
    print(f"\n📁 Found {len(image_files)} images in {directory}")
    print("🔍 Analyzing images...\n")
    
    results = []
    fraudulent_count = 0
    
    for img_path in image_files:
        try:
            result = detector.predict(str(img_path))
            result['filename'] = img_path.name
            results.append(result)
            
            if result['is_fraudulent']:
                fraudulent_count += 1
                print(f"⚠️  {img_path.name}: AI-GENERATED (Confidence: {result['confidence']:.2%})")
            else:
                print(f"✅ {img_path.name}: REAL ARTWORK (Confidence: {result['confidence']:.2%})")
        
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
    
    print(f"\n" + "=" * 70)
    print("BATCH ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"Total images analyzed: {len(results)}")
    print(f"Real artworks: {len(results) - fraudulent_count}")
    print(f"AI-generated (fraudulent): {fraudulent_count}")
    print(f"Fraud rate: {fraudulent_count / len(results) * 100:.1f}%")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    # Example usage
    print("=" * 70)
    print("FRAUD DETECTION INFERENCE MODULE")
    print("=" * 70)
    
    model_path = "models/fraud_detector_resnet50_best.pth"
    
    if not os.path.exists(model_path):
        print(f"\n⚠️  Model not found: {model_path}")
        print("Please train the model first using train_fraud_detector.py")
        print("\nExample usage after training:")
        print("  from fraud_detection_inference import analyze_image")
        print("  result = analyze_image('path/to/image.jpg', 'models/fraud_detector_resnet50_best.pth')")
    else:
        print(f"\n✅ Model found: {model_path}")
        print("\nReady for inference!")
        print("\nExample usage:")
        print("  from fraud_detection_inference import FraudDetector")
        print("  detector = FraudDetector(model_path='models/fraud_detector_resnet50_best.pth')")
        print("  result = detector.predict('path/to/image.jpg')")
    
    print("\n" + "=" * 70)
