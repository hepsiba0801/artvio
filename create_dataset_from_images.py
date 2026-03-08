"""
Script to create artwork dataset CSV from image folders
Scans the Artwork directory and creates a structured CSV file
"""

import os
import pandas as pd
from pathlib import Path

def create_artwork_dataset_from_images(base_path, output_csv):
    """
    Scan image folders and create a CSV dataset
    
    Args:
        base_path: Path to the base Artwork folder
        output_csv: Path where to save the CSV file
    """
    artworks = []
    artwork_id = 1
    
    # Walk through the directory structure
    for root, dirs, files in os.walk(base_path):
        # Get image files
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.jpe'))]
        
        if image_files:
            # Extract category from path
            # Path structure: base_path/Category/Category/image.jpg
            path_parts = Path(root).parts
            
            # Find the category (should be the folder name)
            if len(path_parts) >= 2:
                category = path_parts[-1]
                
                # Skip if it's a test file or not a proper category
                if category.lower() in ['artwork', 'test']:
                    continue
                
                for image_file in image_files:
                    # Create artwork entry
                    artwork = {
                        'artwork_id': artwork_id,
                        'title': Path(image_file).stem.replace('_', ' ').title(),
                        'filename': image_file,
                        'category': category,
                        'description': f"{category} style artwork",
                        'artist': 'Unknown',  # Can be updated if artist info is available
                        'file_path': os.path.join(root, image_file)
                    }
                    artworks.append(artwork)
                    artwork_id += 1
    
    # Create DataFrame
    df = pd.DataFrame(artworks)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    
    print(f"✅ Created dataset with {len(df)} artworks")
    print(f"📊 Categories found: {df['category'].nunique()}")
    print(f"\nCategory breakdown:")
    print(df['category'].value_counts())
    print(f"\n💾 Dataset saved to: {output_csv}")
    
    return df


if __name__ == "__main__":
    # Set paths
    base_path = r"C:\Users\hepsiba preetha\Downloads\Artwork\Artwork"
    output_csv = r"data\artworks.csv"
    
    print("=" * 70)
    print("CREATING ARTWORK DATASET FROM IMAGE FOLDERS")
    print("=" * 70)
    print(f"\n📁 Scanning: {base_path}")
    print(f"📝 Output: {output_csv}\n")
    
    # Create the dataset
    df = create_artwork_dataset_from_images(base_path, output_csv)
    
    print("\n" + "=" * 70)
    print("DATASET CREATED SUCCESSFULLY!")
    print("=" * 70)
    print("\n📋 Sample records:")
    print(df.head(10)[['artwork_id', 'title', 'category']].to_string(index=False))
