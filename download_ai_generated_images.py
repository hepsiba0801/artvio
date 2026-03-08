"""
Script to help download AI-generated artwork images for fraud detection training
Provides multiple methods to obtain AI-generated images
"""

import os
import requests
from pathlib import Path
import time
from PIL import Image
import io

# Target directory for AI-generated images
AI_GENERATED_DIR = r"C:\Users\hepsiba preetha\Downloads\projects\artvio\ai_generated_artwork"

def create_directory_structure():
    """Create directory structure for AI-generated images"""
    os.makedirs(AI_GENERATED_DIR, exist_ok=True)
    print(f"✅ Created directory: {AI_GENERATED_DIR}")

def download_from_urls(urls_file=None):
    """
    Download images from a list of URLs
    
    Args:
        urls_file: Path to text file containing URLs (one per line)
    """
    if urls_file is None:
        print("\n📋 To use this method:")
        print("1. Create a text file (e.g., ai_image_urls.txt)")
        print("2. Add one image URL per line")
        print("3. Run: python download_ai_generated_images.py urls ai_image_urls.txt")
        return
    
    if not os.path.exists(urls_file):
        print(f"❌ File not found: {urls_file}")
        return
    
    with open(urls_file, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]
    
    print(f"\n📥 Downloading {len(urls)} images...")
    
    for i, url in enumerate(urls):
        try:
            print(f"Downloading {i+1}/{len(urls)}: {url[:50]}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Verify it's an image
            img = Image.open(io.BytesIO(response.content))
            
            # Save image
            ext = img.format.lower() if img.format else 'jpg'
            filename = f"ai_generated_{i+1:04d}.{ext}"
            filepath = os.path.join(AI_GENERATED_DIR, filename)
            
            img.save(filepath)
            print(f"  ✅ Saved: {filename}")
            
            # Be respectful - add delay
            time.sleep(1)
            
        except Exception as e:
            print(f"  ❌ Failed: {str(e)}")
    
    print(f"\n✅ Download complete!")

def check_current_images():
    """Check how many AI-generated images are currently available"""
    if not os.path.exists(AI_GENERATED_DIR):
        print(f"❌ Directory not found: {AI_GENERATED_DIR}")
        return 0
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    images = [f for f in os.listdir(AI_GENERATED_DIR) 
              if os.path.splitext(f)[1].lower() in image_extensions]
    
    count = len(images)
    print(f"\n📊 Current AI-generated images: {count}")
    
    if count == 0:
        print("⚠️  No images found. You need to add AI-generated images!")
    elif count < 500:
        print(f"⚠️  Only {count} images. Recommended: 500-1000+ images for good training")
    else:
        print(f"✅ Good! {count} images available")
    
    return count

def show_instructions():
    """Display comprehensive instructions for obtaining AI-generated images"""
    print("""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                  HOW TO GET AI-GENERATED ARTWORK IMAGES                       ║
╚═══════════════════════════════════════════════════════════════════════════════╝

You need 500-1000+ AI-generated artwork images to train the fraud detection model.
Here are your options:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📌 OPTION 1: Download from Public Datasets (EASIEST & RECOMMENDED)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Visit these sources and download AI-generated art:

1. KAGGLE DATASETS:
   🔗 https://www.kaggle.com/datasets
   Search for: "AI generated art", "stable diffusion", "DALL-E images"
   
   Example datasets:
   - "AI-Generated Art Dataset"
   - "Stable Diffusion Generated Images"
   - "Synthetic Art Collection"

2. HUGGING FACE DATASETS:
   🔗 https://huggingface.co/datasets
   Search for: "generated images", "synthetic art"

3. GITHUB REPOSITORIES:
   Search GitHub for: "AI generated art dataset"

📥 After downloading:
   1. Extract the ZIP file
   2. Copy all images to: C:\\Users\\hepsiba preetha\\Downloads\\projects\\artvio\\ai_generated_artwork
   3. Run: python download_ai_generated_images.py check

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📌 OPTION 2: Generate Your Own Images (FREE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Use free AI art generators:

1. BING IMAGE CREATOR (Microsoft - FREE):
   🔗 https://www.bing.com/create
   - Free daily credits
   - Generate 100+ images per day
   - Download and save to ai_generated_artwork folder

2. LEONARDO.AI (FREE TIER):
   🔗 https://leonardo.ai
   - 150 free credits daily
   - High quality images

3. PLAYGROUND AI:
   🔗 https://playgroundai.com
   - 1000 free images per day

4. STABLE DIFFUSION WEB UI (LOCAL):
   🔗 https://github.com/AUTOMATIC1111/stable-diffusion-webui
   - Run on your PC (needs GPU)
   - Generate unlimited images

Example Prompts to Use:
   - "abstract colorful painting"
   - "surrealist artwork with melting clocks"
   - "cubist portrait painting"
   - "impressionist landscape"
   - "modern art digital painting"
   - "expressionist style artwork"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📌 OPTION 3: Download from URL List
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

If you have a list of URLs to AI-generated images:

1. Create a file: ai_image_urls.txt
2. Add URLs (one per line):
   https://example.com/image1.jpg
   https://example.com/image2.jpg
   ...

3. Run: python download_ai_generated_images.py urls ai_image_urls.txt

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📌 OPTION 4: Manual Upload (SIMPLEST)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Simply drag and drop or copy AI-generated images to:
📁 C:\\Users\\hepsiba preetha\\Downloads\\projects\\artvio\\ai_generated_artwork

Accepted formats: .jpg, .jpeg, .png, .webp, .bmp

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📊 RECOMMENDED DATASET SIZE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Minimum:  500 images  (Basic model)
Good:     1,000 images (Better accuracy)
Optimal:  2,000+ images (Best results)

You have 7,294 real artwork images, so aim for at least 1,000 AI-generated images
for balanced training.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ NEXT STEPS AFTER GETTING IMAGES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Check your images:
   python download_ai_generated_images.py check

2. Prepare the dataset:
   python prepare_fraud_dataset.py

3. Train the model:
   python train_fraud_detector.py

4. Deploy the API:
   python fraud_detection_api.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

def main():
    """Main function"""
    import sys
    
    create_directory_structure()
    
    if len(sys.argv) == 1:
        # No arguments - show instructions
        show_instructions()
        check_current_images()
    
    elif sys.argv[1] == 'check':
        # Check current status
        check_current_images()
    
    elif sys.argv[1] == 'urls' and len(sys.argv) == 3:
        # Download from URLs
        download_from_urls(sys.argv[2])
    
    elif sys.argv[1] == 'help':
        # Show instructions
        show_instructions()
    
    else:
        print("Usage:")
        print("  python download_ai_generated_images.py              - Show instructions")
        print("  python download_ai_generated_images.py check        - Check current images")
        print("  python download_ai_generated_images.py urls <file>  - Download from URL list")
        print("  python download_ai_generated_images.py help         - Show detailed instructions")

if __name__ == "__main__":
    main()
