from ultralytics import YOLO
from pathlib import Path
import torch
import yaml
from datetime import datetime

PROJECT_ROOT = Path(r"C:\Documents\Thesis\strawberry_detection")
DATASET_PATH = PROJECT_ROOT / "dataset"
YAML_PATH = DATASET_PATH / "data.yaml"

# Training parameters
MODEL_SIZE = "yolov8n.pt"       
EPOCHS = 150                     
BATCH_SIZE = 16                  
IMAGE_SIZE = 640                 
PATIENCE = 30                    
DEVICE = 0                       # gpu

# Confidence 
CONFIDENCE_THRESHOLD = 0.80      

# Training optimization
WORKERS = 4                      
CACHE = True                    

def check_system():
    """Check if system is ready for training"""
    print("="*70)
    print("SYSTEM CHECK")
    print("="*70)
    
    cuda_available = torch.cuda.is_available()
    print(f"\nCUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU Memory: {gpu_memory:.1f} GB")
        
        if gpu_memory < 4:
            print("\n  Warning: GPU has less than 4GB memory")
            print("   Recommendation: Reduce BATCH_SIZE to 4 or 8")
    else:
        print("\n  WARNING: No GPU detected")
        print("   Training will be VERY slow on CPU")
        print("   Recommendation: Use a computer with NVIDIA GPU")
        response = input("\nContinue anyway? (yes/no): ")
        if response.lower() != 'yes':
            exit()
    
    if not YAML_PATH.exists():
        print(f"\n ERROR: Dataset config not found at {YAML_PATH}")
        print("   Run verify_dataset.py first")
        exit()
    
    print(f"\n✓ Dataset config found: {YAML_PATH.name}")
    
    with open(YAML_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\nDataset Info:")
    print(f"  Classes: {config.get('nc', 'Unknown')}")
    print(f"  Names: {config.get('names', 'Unknown')}")
    
    print("\n" + "="*70)
    return cuda_available

# Train

def train_model():
    """Main training function"""
    
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {MODEL_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Size: {IMAGE_SIZE}")
    print(f"Device: {'GPU' if DEVICE == 0 else 'CPU'}")
    
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    
    print(f"\n Loading pretrained {MODEL_SIZE} model...")
    model = YOLO(MODEL_SIZE)
    
    print("\n Training started...\n")
    print("-"*70)
    
    try:
        results = model.train(
            # Data
            data=str(YAML_PATH),
            
            epochs=EPOCHS,
            patience=PATIENCE,
            
            batch=BATCH_SIZE,
            imgsz=IMAGE_SIZE,
            
            device=DEVICE,
            
            workers=WORKERS,
            cache=CACHE,
            
            project=str(models_dir),
            name='strawberry_training',
            exist_ok=True,
            
            optimizer='AdamW',
            
            save=True,
            save_period=10,  # Save checkpoint every 10 epochs
            
            verbose=True,
            
            deterministic=True,
            seed=42,
            
            # Data augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
        )
        
        print("\n" + "-"*70)
        print(" TRAINING COMPLETED")
        print("-"*70)
        
        return model, results
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n" + "="*70)
            print("ERROR: GPU Out OF Memory")
            print("="*70)
            print("\nSolutions:")
            print("1. Reduce BATCH_SIZE (try 8 or 4)")
            print("2. Reduce IMAGE_SIZE (try 416)")
            print("3. Set CACHE = False")
            print("4. Close other programs using GPU")
            print("\nEdit these values at the top of train_model.py")
        else:
            print(f"\n ERROR: {e}")
        exit()
    except KeyboardInterrupt:
        print("\n\n  Training interrupted by user")
        exit()

# Validation


def validate_and_save(model):
    """Validate model and save best weights"""
    
    print("\n" + "="*70)
    print("VALIDATION")
    print("="*70)
    
    # Validate
    print("\n Running validation")
    metrics = model.val()
    print("\n" + "-"*70)
    print("PERFORMANCE METRICS")
    print("-"*70)
    
    map50 = metrics.box.map50
    map50_95 = metrics.box.map
    precision = metrics.box.mp
    recall = metrics.box.mr
    
    print(f"\nmAP@0.5:    {map50:.4f} ({map50*100:.2f}%)")
    print(f"mAP@0.5-95: {map50_95:.4f} ({map50_95*100:.2f}%)")
    print(f"Precision:  {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:     {recall:.4f} ({recall*100:.2f}%)")
    
    print("\n" + "-"*70)
    if map50 >= CONFIDENCE_THRESHOLD:
        print(f"Model exceeds target confidence of {CONFIDENCE_THRESHOLD}")
        print(f"   Achieved: {map50:.4f} (target: {CONFIDENCE_THRESHOLD})")
    else:
        print(f"Model below target confidence")
        print(f"   Achieved: {map50:.4f} (target: {CONFIDENCE_THRESHOLD})")
        print("\nRecommendations:")
        print("1. Train longer (increase EPOCHS)")
        print("2. Use larger model (yolov8s or yolov8m)")
        print("3. Add more training data")
        print("4. Check dataset quality")
    
    weights_dir = PROJECT_ROOT / "models" / "strawberry_training" / "weights"
    best_pt = weights_dir / "best.pt"
    
    if best_pt.exists():
        import shutil
        destination = PROJECT_ROOT / "models" / "best.pt"
        shutil.copy(best_pt, destination)
        
        print("\n" + "="*70)
        print("MODEL SAVED")
        print("="*70)
        print(f"\nBest model saved to:")
        print(f"  Main: {destination}")
        print(f"  Backup: {best_pt}")
        print(f"\nFile size: {destination.stat().st_size / 1024**2:.1f} MB")
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        print("\n1. Test the model:")
        print("   python test_model.py")
        print("\n2. Use with RealSense camera:")
        print("   python realsense_live.py")
        print("\n3. Find detailed results in:")
        print(f"   {weights_dir.parent}")
        
    else:
        print(f"\nERROR: best.pt not found at {best_pt}")
    
    print("\n" + "="*70)


# MAIN

if __name__ == "__main__":
    
    print("\n")
    print("*"*70)
    print("*" + " "*68 + "*")
    print("*" + "  YOLOv8 STRAWBERRY DETECTION TRAINING".center(68) + "*")
    print("*" + " "*68 + "*")
    print("*"*70)
    
    check_system()
    
    print("\nReady to start training!")
    response = input("\nStart training? (yes/no): ")
    
    if response.lower() != 'yes':
        print("Training cancelled.")
        exit()
    
    # Train
    model, results = train_model()
    
    # Validate
    validate_and_save(model)

    print("\nTraining finished\n")
    input("Press Enter to exit...")