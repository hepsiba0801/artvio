"""
Dataset utilities for Fraud Detection System
Handles loading and preprocessing of real and AI-generated artwork images
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import shutil


class ArtworkDataset(Dataset):
    """
    Custom Dataset for loading artwork images
    Supports binary classification: Real vs AI-Generated
    """
    
    def __init__(self, root_dir: str, transform=None, class_mapping: Dict[str, int] = None):
        """
        Args:
            root_dir: Root directory containing subdirectories for each class
            transform: Optional transformations to apply to images
            class_mapping: Optional mapping from class names to indices
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Default class mapping
        if class_mapping is None:
            self.class_mapping = {
                'real_artwork': 0,
                'ai_generated': 1
            }
        else:
            self.class_mapping = class_mapping
        
        # Reverse mapping
        self.idx_to_class = {v: k for k, v in self.class_mapping.items()}
        
        # Load all image paths and labels
        self.image_paths = []
        self.labels = []
        
        self._load_dataset()
    
    def _load_dataset(self):
        """Load all image paths and their labels"""
        for class_name, class_idx in self.class_mapping.items():
            class_dir = os.path.join(self.root_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Directory {class_dir} not found. Skipping...")
                continue
            
            # Get all image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.jpe']
            
            for root, _, files in os.walk(class_dir):
                for file in files:
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        img_path = os.path.join(root, file)
                        self.image_paths.append(img_path)
                        self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images")
        print(f"Class distribution:")
        for class_name, class_idx in self.class_mapping.items():
            count = self.labels.count(class_idx)
            print(f"  {class_name}: {count} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """Get image and label at index"""
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image if loading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced datasets"""
        class_counts = [self.labels.count(i) for i in range(len(self.class_mapping))]
        total_samples = len(self.labels)
        
        # Inverse frequency weighting
        weights = [total_samples / (len(class_counts) * count) if count > 0 else 0 
                   for count in class_counts]
        
        return torch.tensor(weights, dtype=torch.float32)


def prepare_dataset_structure(source_real_dir: str, 
                              source_ai_dir: str, 
                              target_dir: str = "fraud_detection_dataset",
                              train_split: float = 0.8,
                              max_images_per_class: int = None):
    """
    Prepare dataset structure for fraud detection training
    
    Args:
        source_real_dir: Directory containing real artwork images
        source_ai_dir: Directory containing AI-generated images
        target_dir: Target directory for organized dataset
        train_split: Proportion of data for training (rest for validation)
        max_images_per_class: Maximum images to use per class (for testing)
        
    Returns:
        Dictionary with dataset statistics
    """
    print("=" * 70)
    print("PREPARING FRAUD DETECTION DATASET")
    print("=" * 70)
    
    # Create directory structure
    train_real = os.path.join(target_dir, 'train', 'real_artwork')
    train_ai = os.path.join(target_dir, 'train', 'ai_generated')
    val_real = os.path.join(target_dir, 'val', 'real_artwork')
    val_ai = os.path.join(target_dir, 'val', 'ai_generated')
    
    os.makedirs(train_real, exist_ok=True)
    os.makedirs(train_ai, exist_ok=True)
    os.makedirs(val_real, exist_ok=True)
    os.makedirs(val_ai, exist_ok=True)
    
    def copy_images(source_dir, train_dest, val_dest, split_ratio):
        """Copy images from source to train/val directories"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.jpe']
        image_files = []
        
        # Collect all image files
        for root, _, files in os.walk(source_dir):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(root, file))
        
        # Limit number of images if specified
        if max_images_per_class and len(image_files) > max_images_per_class:
            np.random.shuffle(image_files)
            image_files = image_files[:max_images_per_class]
        
        # Split into train and validation
        np.random.shuffle(image_files)
        split_idx = int(len(image_files) * split_ratio)
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]
        
        # Copy files
        for i, img_path in enumerate(train_files):
            dest_path = os.path.join(train_dest, f"{Path(img_path).stem}_{i}{Path(img_path).suffix}")
            shutil.copy2(img_path, dest_path)
        
        for i, img_path in enumerate(val_files):
            dest_path = os.path.join(val_dest, f"{Path(img_path).stem}_{i}{Path(img_path).suffix}")
            shutil.copy2(img_path, dest_path)
        
        return len(train_files), len(val_files)
    
    # Copy real artworks
    print("\n📁 Processing real artwork images...")
    if os.path.exists(source_real_dir):
        train_real_count, val_real_count = copy_images(source_real_dir, train_real, val_real, train_split)
        print(f"   ✅ Train: {train_real_count} | Val: {val_real_count}")
    else:
        print(f"   ⚠️  Directory not found: {source_real_dir}")
        train_real_count = val_real_count = 0
    
    # Copy AI-generated artworks
    print("\n📁 Processing AI-generated images...")
    if os.path.exists(source_ai_dir):
        train_ai_count, val_ai_count = copy_images(source_ai_dir, train_ai, val_ai, train_split)
        print(f"   ✅ Train: {train_ai_count} | Val: {val_ai_count}")
    else:
        print(f"   ⚠️  Directory not found: {source_ai_dir}")
        print(f"   💡 Tip: Create a folder with AI-generated images at: {source_ai_dir}")
        train_ai_count = val_ai_count = 0
    
    stats = {
        'train': {
            'real_artwork': train_real_count,
            'ai_generated': train_ai_count,
            'total': train_real_count + train_ai_count
        },
        'val': {
            'real_artwork': val_real_count,
            'ai_generated': val_ai_count,
            'total': val_real_count + val_ai_count
        }
    }
    
    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)
    print(f"\n📊 Dataset Statistics:")
    print(f"   Training Set: {stats['train']['total']} images")
    print(f"     - Real artwork: {stats['train']['real_artwork']}")
    print(f"     - AI-generated: {stats['train']['ai_generated']}")
    print(f"\n   Validation Set: {stats['val']['total']} images")
    print(f"     - Real artwork: {stats['val']['real_artwork']}")
    print(f"     - AI-generated: {stats['val']['ai_generated']}")
    print(f"\n📁 Dataset location: {target_dir}")
    
    return stats


def create_dataloaders(dataset_dir: str,
                       batch_size: int = 32,
                       image_size: int = 224,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders
    
    Args:
        dataset_dir: Root directory of the dataset
        batch_size: Batch size for training
        image_size: Image size for resizing
        num_workers: Number of workers for data loading
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    from fraud_detection_model import get_image_transforms
    
    # Get transforms
    train_transform = get_image_transforms(image_size=image_size, mode='train')
    val_transform = get_image_transforms(image_size=image_size, mode='val')
    
    # Create datasets
    train_dataset = ArtworkDataset(
        root_dir=os.path.join(dataset_dir, 'train'),
        transform=train_transform
    )
    
    val_dataset = ArtworkDataset(
        root_dir=os.path.join(dataset_dir, 'val'),
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Example usage
    print("Testing dataset utilities...\n")
    
    # Prepare dataset (using existing artwork as "real" class)
    real_art_dir = r"C:\Users\hepsiba preetha\Downloads\Artwork\Artwork"
    ai_generated_dir = r"C:\Users\hepsiba preetha\Downloads\ai_generated_artwork"
    
    # For demonstration, prepare a small dataset
    print("Note: You'll need to provide AI-generated images for the 'ai_generated' class")
    print(f"Please place AI-generated images in: {ai_generated_dir}\n")
    
    # Uncomment to prepare dataset:
    # stats = prepare_dataset_structure(
    #     source_real_dir=real_art_dir,
    #     source_ai_dir=ai_generated_dir,
    #     target_dir="fraud_detection_dataset",
    #     train_split=0.8,
    #     max_images_per_class=1000  # Limit for testing
    # )
    
    print("✅ Dataset utilities ready to use!")
