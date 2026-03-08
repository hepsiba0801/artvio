"""
Fraud Detection Model for Artisan Marketplace
Binary classification: Real Artwork vs AI-Generated Artwork
Uses transfer learning with pretrained CNN models (ResNet/EfficientNet)
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from typing import Tuple, Dict
import numpy as np


class ArtworkFraudDetector(nn.Module):
    """
    Binary classification model for detecting AI-generated artwork
    Uses transfer learning with pretrained ResNet50 or EfficientNet
    """
    
    def __init__(self, model_name: str = 'resnet50', pretrained: bool = True, freeze_base: bool = True):
        """
        Initialize the fraud detection model
        
        Args:
            model_name: Name of the base model ('resnet50', 'resnet18', 'efficientnet_b0', 'efficientnet_b3')
            pretrained: Whether to use pretrained weights
            freeze_base: Whether to freeze the base model layers (transfer learning)
        """
        super(ArtworkFraudDetector, self).__init__()
        
        self.model_name = model_name
        
        # Load pretrained model
        if model_name == 'resnet50':
            self.base_model = models.resnet50(pretrained=pretrained)
            num_features = self.base_model.fc.in_features
            # Replace final layer for binary classification
            self.base_model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 2)  # Binary classification: real vs AI-generated
            )
            
        elif model_name == 'resnet18':
            self.base_model = models.resnet18(pretrained=pretrained)
            num_features = self.base_model.fc.in_features
            self.base_model.fc = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 2)
            )
            
        elif model_name == 'efficientnet_b0':
            self.base_model = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.base_model.classifier[1].in_features
            self.base_model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 2)
            )
            
        elif model_name == 'efficientnet_b3':
            self.base_model = models.efficientnet_b3(pretrained=pretrained)
            num_features = self.base_model.classifier[1].in_features
            self.base_model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 2)
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Freeze base model layers for transfer learning
        if freeze_base:
            self._freeze_base_layers()
    
    def _freeze_base_layers(self):
        """Freeze all base model layers except the final classifier"""
        for name, param in self.base_model.named_parameters():
            if 'fc' not in name and 'classifier' not in name:
                param.requires_grad = False
    
    def unfreeze_base_layers(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.base_model.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        """Forward pass through the model"""
        return self.base_model(x)
    
    def predict_proba(self, x):
        """
        Get prediction probabilities
        
        Args:
            x: Input tensor (batch of images)
            
        Returns:
            Softmax probabilities for each class
        """
        with torch.no_grad():
            outputs = self.forward(x)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities
    
    def predict(self, x, threshold: float = 0.5):
        """
        Make binary prediction
        
        Args:
            x: Input tensor (batch of images)
            threshold: Threshold for classification (default: 0.5)
            
        Returns:
            Predicted class labels
        """
        probabilities = self.predict_proba(x)
        # Class 0: Real artwork, Class 1: AI-generated
        predictions = (probabilities[:, 1] > threshold).long()
        return predictions


def get_image_transforms(image_size: int = 224, mode: str = 'train') -> transforms.Compose:
    """
    Get image preprocessing transforms
    
    Args:
        image_size: Target image size (default: 224 for ResNet/EfficientNet)
        mode: 'train' or 'val' - applies different augmentations
        
    Returns:
        Composed transforms
    """
    if mode == 'train':
        # Training transforms with data augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]     # ImageNet std
            )
        ])
    else:
        # Validation/Test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
    """
    Get transforms for inference/production use
    
    Args:
        image_size: Target image size
        
    Returns:
        Composed transforms for inference
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve
    """
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, verbose: bool = True):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_weights = None
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_weights = model.state_dict()
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            if self.verbose:
                print(f'Validation loss decreased ({self.best_loss:.6f} --> {val_loss:.6f})')
            self.best_loss = val_loss
            self.best_model_weights = model.state_dict()
            self.counter = 0
        
        return self.early_stop


def calculate_metrics(predictions: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """
    Calculate classification metrics
    
    Args:
        predictions: Predicted labels
        labels: True labels
        
    Returns:
        Dictionary of metrics
    """
    # Convert to numpy for easier calculation
    preds = predictions.cpu().numpy()
    true_labels = labels.cpu().numpy()
    
    # Calculate metrics
    correct = (preds == true_labels).sum()
    total = len(true_labels)
    accuracy = correct / total
    
    # True Positives, False Positives, True Negatives, False Negatives
    tp = ((preds == 1) & (true_labels == 1)).sum()
    fp = ((preds == 1) & (true_labels == 0)).sum()
    tn = ((preds == 0) & (true_labels == 0)).sum()
    fn = ((preds == 0) & (true_labels == 1)).sum()
    
    # Precision, Recall, F1-Score
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'true_positives': int(tp),
        'false_positives': int(fp),
        'true_negatives': int(tn),
        'false_negatives': int(fn)
    }


if __name__ == "__main__":
    # Example usage
    print("=" * 70)
    print("ARTWORK FRAUD DETECTION MODEL")
    print("=" * 70)
    
    # Create model
    print("\n📦 Creating model...")
    model = ArtworkFraudDetector(model_name='resnet50', pretrained=True)
    
    print(f"✅ Model created: {model.model_name}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test forward pass
    print("\n🧪 Testing forward pass...")
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    probabilities = model.predict_proba(dummy_input)
    
    print(f"✅ Output shape: {output.shape}")
    print(f"✅ Probabilities: Real={probabilities[0, 0]:.4f}, AI-Generated={probabilities[0, 1]:.4f}")
    
    # Get transforms
    print("\n🎨 Image transforms:")
    train_transform = get_image_transforms(mode='train')
    val_transform = get_image_transforms(mode='val')
    print("✅ Training transforms created (with augmentation)")
    print("✅ Validation transforms created (no augmentation)")
    
    print("\n" + "=" * 70)
    print("Model ready for training!")
    print("=" * 70)
