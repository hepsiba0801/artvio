"""
Monitor Training Progress
Check the current status of model training
"""

import os
import time
from pathlib import Path
import json

def check_training_status():
    """Check if training is running and show progress"""
    print("╔═══════════════════════════════════════════════════════════════════════════════╗")
    print("║                    TRAINING PROGRESS MONITOR                                  ║")
    print("╚═══════════════════════════════════════════════════════════════════════════════╝\n")
    
    # Check for model files
    models_dir = Path('models')
    if not models_dir.exists():
        print("❌ Models directory not found. Training hasn't started yet.")
        return
    
    # Look for training files
    best_model = models_dir / 'fraud_detector_resnet50_best.pth'
    checkpoint = models_dir / 'fraud_detector_resnet50_checkpoint.pth'
    log_file = models_dir / 'training_log.json'
    
    print("📁 Training Files Status:")
    print(f"   Best Model: {'✅ Found' if best_model.exists() else '❌ Not found'}")
    print(f"   Checkpoint: {'✅ Found' if checkpoint.exists() else '❌ Not found'}")
    print(f"   Training Log: {'✅ Found' if log_file.exists() else '❌ Not found'}")
    
    # Read training log if it exists
    if log_file.exists():
        print("\n📊 Training Progress:")
        with open(log_file, 'r') as f:
            logs = json.load(f)
        
        if logs:
            latest = logs[-1]
            print(f"\n   Current Epoch: {latest.get('epoch', 'N/A')}/20")
            print(f"   Training Loss: {latest.get('train_loss', 0):.4f}")
            print(f"   Training Accuracy: {latest.get('train_accuracy', 0):.2%}")
            print(f"   Validation Loss: {latest.get('val_loss', 0):.4f}")
            print(f"   Validation Accuracy: {latest.get('val_accuracy', 0):.2%}")
            print(f"   Best Validation Accuracy: {latest.get('best_val_accuracy', 0):.2%}")
            
            # Show progress over epochs
            if len(logs) > 1:
                print("\n📈 Accuracy Trend (last 5 epochs):")
                for log in logs[-5:]:
                    epoch = log.get('epoch', 0)
                    val_acc = log.get('val_accuracy', 0)
                    train_acc = log.get('train_accuracy', 0)
                    print(f"      Epoch {epoch:2d}: Train {train_acc:.2%} | Val {val_acc:.2%}")
        else:
            print("   Log file is empty. Training just started.")
    
    # Check model file size and modification time
    if best_model.exists():
        size_mb = best_model.stat().st_size / (1024 * 1024)
        mod_time = best_model.stat().st_mtime
        mod_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mod_time))
        
        print(f"\n📦 Best Model Info:")
        print(f"   File: {best_model.name}")
        print(f"   Size: {size_mb:.1f} MB")
        print(f"   Last Updated: {mod_time_str}")
        
        # Check if recently updated (within last 5 minutes)
        time_diff = time.time() - mod_time
        if time_diff < 300:  # 5 minutes
            print(f"   Status: 🟢 Recently updated ({int(time_diff)} seconds ago)")
            print("   Training is likely still running...")
        else:
            print(f"   Status: 🟡 Last updated {int(time_diff/60)} minutes ago")
            if time_diff > 3600:  # 1 hour
                print("   Training may have completed or stopped.")
    
    print("\n" + "="*80)
    print("💡 Instructions:")
    print("="*80)
    print()
    print("   While Training is Running:")
    print("   → Run this script to check progress: python monitor_training.py")
    print()
    print("   After Training Completes:")
    print("   → Check accuracy: python check_model_accuracy.py")
    print("   → Deploy the API: python fraud_detection_api.py")
    print()
    print("="*80 + "\n")

if __name__ == "__main__":
    check_training_status()
