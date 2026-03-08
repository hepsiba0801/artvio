"""
Prepare Dataset for Fraud Detection Training
Organizes real and AI-generated artwork into train/val splits
"""

import os
import shutil
from pathlib import Path
import random
from PIL import Image

# Configuration
REAL_ARTWORK_DIR = r"C:\Users\hepsiba preetha\Downloads\projects\artvio\Artwork"
AI_GENERATED_DIR = r"C:\Users\hepsiba preetha\Downloads\projects\artvio\ai_generated_artwork"
OUTPUT_DIR = r"C:\Users\hepsiba preetha\Downloads\projects\artvio\fraud_detection_dataset"
TRAIN_SPLIT = 0.8  # 80% train, 20% validation
MAX_IMAGES_PER_CLASS = 2000  # Limit to balance dataset
RANDOM_SEED = 42

def collect_images_from_directory(directory):
    """Recursively collect all image files from directory"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    image_files = []
    
    if not os.path.exists(directory):
        print(f"❌ Directory not found: {directory}")
        return []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_files.append(os.path.join(root, file))
    
    return image_files

def verify_image(image_path):
    """Verify that image can be opened and is valid"""
    try:
        img = Image.open(image_path)
        img.verify()
        return True
    except Exception as e:
        print(f"  ⚠️ Invalid image {os.path.basename(image_path)}: {e}")
        return False

def prepare_dataset():
    """Prepare the fraud detection dataset"""
    print("╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║              PREPARING FRAUD DETECTION DATASET                                ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝\n")
    
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    
    # Step 1: Collect real artwork images
    print("📁 Step 1: Collecting real artwork images...")
    real_images = collect_images_from_directory(REAL_ARTWORK_DIR)
    print(f"   Found {len(real_images)} real artwork images")
    
    # Step 2: Collect AI-generated images
    print("\n📁 Step 2: Collecting AI-generated artwork images...")
    ai_images = collect_images_from_directory(AI_GENERATED_DIR)
    print(f"   Found {len(ai_images)} AI-generated images")
    
    # Check if we have enough images
    if len(real_images) == 0:
        print("\n❌ ERROR: No real artwork images found!")
        print(f"   Expected location: {REAL_ARTWORK_DIR}")
        return
    
    if len(ai_images) == 0:
        print("\n❌ ERROR: No AI-generated images found!")
        print(f"   Expected location: {AI_GENERATED_DIR}")
        print("\n💡 Please run: python download_ai_generated_images.py")
        print("   to get instructions on obtaining AI-generated images.")
        return
    
    # Recommend balanced dataset
    min_class_size = min(len(real_images), len(ai_images))
    if len(real_images) != len(ai_images):
        print(f"\n⚠️  Imbalanced dataset detected:")
        print(f"   Real artwork: {len(real_images)}")
        print(f"   AI-generated: {len(ai_images)}")
        print(f"\n💡 Recommendation: Get more AI-generated images to balance the dataset")
        print(f"   Target: {len(real_images)} AI-generated images")
        
        if len(ai_images) < 500:
            print(f"\n❌ Too few AI-generated images ({len(ai_images)}). Need at least 500.")
            print("   Please add more AI-generated images before continuing.")
            return
    
    # Limit images per class for balanced training
    if len(real_images) > MAX_IMAGES_PER_CLASS:
        print(f"\n✂️  Limiting real artwork to {MAX_IMAGES_PER_CLASS} images (randomly selected)")
        random.shuffle(real_images)
        real_images = real_images[:MAX_IMAGES_PER_CLASS]
    
    if len(ai_images) > MAX_IMAGES_PER_CLASS:
        print(f"✂️  Limiting AI-generated to {MAX_IMAGES_PER_CLASS} images (randomly selected)")
        random.shuffle(ai_images)
        ai_images = ai_images[:MAX_IMAGES_PER_CLASS]
    
    # Balance the dataset
    min_size = min(len(real_images), len(ai_images))
    if len(real_images) > min_size:
        random.shuffle(real_images)
        real_images = real_images[:min_size]
    if len(ai_images) > min_size:
        random.shuffle(ai_images)
        ai_images = ai_images[:min_size]
    
    print(f"\n📊 Balanced dataset:")
    print(f"   Real artwork: {len(real_images)}")
    print(f"   AI-generated: {len(ai_images)}")
    print(f"   Total: {len(real_images) + len(ai_images)}")
    
    # Step 3: Split into train/val
    print(f"\n✂️  Step 3: Splitting into train ({int(TRAIN_SPLIT*100)}%) / val ({int((1-TRAIN_SPLIT)*100)}%)...")
    
    random.shuffle(real_images)
    random.shuffle(ai_images)
    
    real_split_idx = int(len(real_images) * TRAIN_SPLIT)
    ai_split_idx = int(len(ai_images) * TRAIN_SPLIT)
    
    real_train = real_images[:real_split_idx]
    real_val = real_images[real_split_idx:]
    
    ai_train = ai_images[:ai_split_idx]
    ai_val = ai_images[ai_split_idx:]
    
    print(f"   Train: {len(real_train)} real + {len(ai_train)} AI = {len(real_train) + len(ai_train)} total")
    print(f"   Val:   {len(real_val)} real + {len(ai_val)} AI = {len(real_val) + len(ai_val)} total")
    
    # Step 4: Create directory structure
    print(f"\n📁 Step 4: Creating directory structure...")
    
    # Remove existing dataset if it exists
    if os.path.exists(OUTPUT_DIR):
        print(f"   Removing existing dataset...")
        shutil.rmtree(OUTPUT_DIR)
    
    # Create directories
    train_real_dir = os.path.join(OUTPUT_DIR, 'train', 'real_artwork')
    train_ai_dir = os.path.join(OUTPUT_DIR, 'train', 'ai_generated')
    val_real_dir = os.path.join(OUTPUT_DIR, 'val', 'real_artwork')
    val_ai_dir = os.path.join(OUTPUT_DIR, 'val', 'ai_generated')
    
    os.makedirs(train_real_dir, exist_ok=True)
    os.makedirs(train_ai_dir, exist_ok=True)
    os.makedirs(val_real_dir, exist_ok=True)
    os.makedirs(val_ai_dir, exist_ok=True)
    
    print(f"   ✅ Created: {OUTPUT_DIR}")
    
    # Step 5: Copy images
    print(f"\n📋 Step 5: Copying and validating images...")
    
    def copy_images(image_list, dest_dir, label):
        """Copy images to destination, validating each one"""
        copied = 0
        failed = 0
        for i, src_path in enumerate(image_list):
            if verify_image(src_path):
                ext = os.path.splitext(src_path)[1]
                dest_filename = f"{label}_{i+1:05d}{ext}"
                dest_path = os.path.join(dest_dir, dest_filename)
                shutil.copy2(src_path, dest_path)
                copied += 1
            else:
                failed += 1
            
            # Progress
            if (i + 1) % 100 == 0:
                print(f"   Progress: {i+1}/{len(image_list)} images processed...")
        
        print(f"   ✅ {label}: {copied} copied, {failed} failed")
        return copied, failed
    
    print("\n   Copying training images...")
    copy_images(real_train, train_real_dir, "real")
    copy_images(ai_train, train_ai_dir, "ai")
    
    print("\n   Copying validation images...")
    copy_images(real_val, val_real_dir, "real")
    copy_images(ai_val, val_ai_dir, "ai")
    
    # Step 6: Create dataset info file
    print(f"\n📄 Step 6: Creating dataset info file...")
    
    info_file = os.path.join(OUTPUT_DIR, 'dataset_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("FRAUD DETECTION DATASET\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Created: {Path(info_file).stat().st_mtime}\n")
        f.write(f"Random Seed: {RANDOM_SEED}\n")
        f.write(f"Train/Val Split: {TRAIN_SPLIT:.0%} / {1-TRAIN_SPLIT:.0%}\n\n")
        f.write("DATASET STATISTICS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Training Set:\n")
        f.write(f"  - Real Artwork: {len(real_train)}\n")
        f.write(f"  - AI Generated: {len(ai_train)}\n")
        f.write(f"  - Total: {len(real_train) + len(ai_train)}\n\n")
        f.write(f"Validation Set:\n")
        f.write(f"  - Real Artwork: {len(real_val)}\n")
        f.write(f"  - AI Generated: {len(ai_val)}\n")
        f.write(f"  - Total: {len(real_val) + len(ai_val)}\n\n")
        f.write(f"Grand Total: {len(real_images) + len(ai_images)}\n\n")
        f.write("DIRECTORY STRUCTURE:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{OUTPUT_DIR}/\n")
        f.write(f"├── train/\n")
        f.write(f"│   ├── real_artwork/     ({len(real_train)} images)\n")
        f.write(f"│   └── ai_generated/     ({len(ai_train)} images)\n")
        f.write(f"└── val/\n")
        f.write(f"    ├── real_artwork/     ({len(real_val)} images)\n")
        f.write(f"    └── ai_generated/     ({len(ai_val)} images)\n")
    
    print(f"   ✅ Dataset info saved to: {info_file}")
    
    # Final summary
    print("\n" + "="*80)
    print("✅ DATASET PREPARATION COMPLETE!")
    print("="*80)
    print(f"\n📁 Dataset Location: {OUTPUT_DIR}")
    print(f"\n📊 Summary:")
    print(f"   Training:   {len(real_train) + len(ai_train):,} images")
    print(f"   Validation: {len(real_val) + len(ai_val):,} images")
    print(f"   Total:      {len(real_images) + len(ai_images):,} images")
    print(f"\n✅ Next Step: Train the model")
    print(f"   python train_fraud_detector.py")
    print("="*80 + "\n")

if __name__ == "__main__":
    prepare_dataset()
