"""
Training Script for Artwork Fraud Detection Model
Trains a binary classifier to detect AI-generated vs Real artwork
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from datetime import datetime
import json
import os

from fraud_detection_model import (
    ArtworkFraudDetector, 
    EarlyStopping, 
    calculate_metrics
)
from fraud_detection_dataset import create_dataloaders


class FraudDetectionTrainer:
    """
    Trainer class for the fraud detection model
    """
    
    def __init__(self, 
                 model: ArtworkFraudDetector,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: str = None,
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-4):
        """
        Initialize the trainer
        
        Args:
            model: The fraud detection model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on ('cuda' or 'cpu')
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization parameter
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer - Adam with weight decay
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_metrics': [],
            'val_metrics': []
        }
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        all_predictions = []
        all_labels = []
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Print progress
            if (batch_idx + 1) % 10 == 0:
                print(f'   Batch [{batch_idx + 1}/{len(self.train_loader)}], Loss: {loss.item():.4f}')
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(self.train_loader)
        epoch_metrics = calculate_metrics(
            torch.tensor(all_predictions),
            torch.tensor(all_labels)
        )
        
        return epoch_loss, epoch_metrics
    
    def validate_epoch(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Track metrics
                running_loss += loss.item()
                
                # Get predictions
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(self.val_loader)
        epoch_metrics = calculate_metrics(
            torch.tensor(all_predictions),
            torch.tensor(all_labels)
        )
        
        return epoch_loss, epoch_metrics
    
    def train(self, 
              num_epochs: int = 20,
              early_stopping_patience: int = 7,
              save_dir: str = 'models',
              model_name: str = 'fraud_detector'):
        """
        Train the model
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            save_dir: Directory to save model checkpoints
            model_name: Name for the saved model
        """
        print("=" * 70)
        print("STARTING FRAUD DETECTION MODEL TRAINING")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Model: {self.model.model_name}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Number of epochs: {num_epochs}")
        print("=" * 70)
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Early stopping
        early_stopping = EarlyStopping(patience=early_stopping_patience, verbose=True)
        
        # Training loop
        best_val_acc = 0.0
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
            print("-" * 70)
            
            # Train
            print("Training...")
            train_loss, train_metrics = self.train_epoch()
            
            # Validate
            print("\nValidating...")
            val_loss, val_metrics = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            
            # Print epoch results
            epoch_time = time.time() - epoch_start
            print(f"\n📊 Epoch {epoch + 1} Results (Time: {epoch_time:.2f}s):")
            print(f"   Training   - Loss: {train_loss:.4f} | Acc: {train_metrics['accuracy']:.4f} | F1: {train_metrics['f1_score']:.4f}")
            print(f"   Validation - Loss: {val_loss:.4f} | Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1_score']:.4f}")
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                self.save_model(
                    os.path.join(save_dir, f'{model_name}_best.pth'),
                    epoch + 1,
                    val_metrics
                )
                print(f"   ✅ New best model saved! (Validation Acc: {best_val_acc:.4f})")
            
            # Check early stopping
            if early_stopping(val_loss, self.model):
                print("\n⚠️  Early stopping triggered!")
                # Load best model weights
                self.model.load_state_dict(early_stopping.best_model_weights)
                break
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Total training time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        # Save final model
        final_path = os.path.join(save_dir, f'{model_name}_final.pth')
        self.save_model(final_path, num_epochs, val_metrics)
        
        # Save training history
        self.save_history(os.path.join(save_dir, f'{model_name}_history.json'))
        
        # Plot training curves
        self.plot_training_history(os.path.join(save_dir, f'{model_name}_training_curves.png'))
    
    def save_model(self, filepath: str, epoch: int, metrics: dict):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'model_name': self.model.model_name
        }, filepath)
        print(f"   💾 Model saved to: {filepath}")
    
    def save_history(self, filepath: str):
        """Save training history to JSON"""
        # Convert numpy types to Python types
        history_serializable = {}
        for key, value in self.history.items():
            if isinstance(value[0], dict):
                # Handle metrics dictionaries
                history_serializable[key] = [
                    {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                     for k, v in item.items()}
                    for item in value
                ]
            else:
                history_serializable[key] = [float(v) for v in value]
        
        with open(filepath, 'w') as f:
            json.dump(history_serializable, f, indent=2)
        print(f"   📝 Training history saved to: {filepath}")
    
    def plot_training_history(self, filepath: str):
        """Plot and save training curves"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        axes[0].plot(self.history['train_loss'], label='Training Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Validation Loss', marker='s')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot accuracy
        axes[1].plot(self.history['train_acc'], label='Training Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Validation Accuracy', marker='s')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"   📊 Training curves saved to: {filepath}")
        plt.close()


def main():
    """Main training function"""
    
    # Configuration
    CONFIG = {
        'dataset_dir': 'fraud_detection_dataset',
        'model_name': 'resnet50',  # 'resnet50', 'resnet18', 'efficientnet_b0', 'efficientnet_b3'
        'batch_size': 32,
        'image_size': 224,
        'num_epochs': 20,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'early_stopping_patience': 7,
        'num_workers': 4,
        'pretrained': True,
        'freeze_base': True
    }
    
    print("Configuration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    
    # Create dataloaders
    print("\n📦 Loading dataset...")
    train_loader, val_loader = create_dataloaders(
        dataset_dir=CONFIG['dataset_dir'],
        batch_size=CONFIG['batch_size'],
        image_size=CONFIG['image_size'],
        num_workers=CONFIG['num_workers']
    )
    
    # Create model
    print(f"\n🤖 Creating model: {CONFIG['model_name']}")
    model = ArtworkFraudDetector(
        model_name=CONFIG['model_name'],
        pretrained=CONFIG['pretrained'],
        freeze_base=CONFIG['freeze_base']
    )
    
    # Create trainer
    trainer = FraudDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # Train
    trainer.train(
        num_epochs=CONFIG['num_epochs'],
        early_stopping_patience=CONFIG['early_stopping_patience'],
        model_name=f"fraud_detector_{CONFIG['model_name']}"
    )


if __name__ == "__main__":
    main()
