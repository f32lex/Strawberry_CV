import os
from pathlib import Path
import yaml
from collections import defaultdict

def verify_dataset(dataset_path):
    """
    Verify YOLOv8 dataset structure and contents
    
    Args:
        dataset_path: Path to dataset folder
    """
    dataset_path = Path(dataset_path)
    
    print("="*70)
    print("DATASET VERIFICATION")
    print("="*70)
    print(f"\nDataset location: {dataset_path.absolute()}")
    
    # Check if dataset exists
    if not dataset_path.exists():
        print(f"\nERROR: Dataset not found at {dataset_path}")
        return False
    
    # Check for data.yaml
    yaml_path = dataset_path / 'data.yaml'
    if not yaml_path.exists():
        print("\nERROR: data.yaml not found")
        print("Looking for alternative names...")
        
        # Check for alternative yaml names
        alternatives = ['dataset.yaml', 'config.yaml', 'data.yml']
        for alt in alternatives:
            alt_path = dataset_path / alt
            if alt_path.exists():
                yaml_path = alt_path
                print(f"Found: {alt}")
                break
        else:
            print("No YAML config file found")
            return False
    
    # Read YAML
    print(f"\nFound configuration file: {yaml_path.name}")
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print("\nConfiguration:")
    print(f"  Classes: {config.get('nc', 'Unknown')}")
    print(f"  Names: {config.get('names', 'Unknown')}")
    
    # Check splits
    splits = ['train', 'valid', 'test']
    split_info = {}
    
    print("\n" + "-"*70)
    print("CHECKING DATASET SPLITS")
    print("-"*70)
    
    for split in splits:
        # Check if split exists in config
        split_key = split if split in config else (split + 'al' if split == 'valid' else None)
        
        # Find images directory
        img_dir = None
        possible_paths = [
            dataset_path / split / 'images',
            dataset_path / split,
            dataset_path / (split + 'al') / 'images',  # for 'valid' vs 'validation'
        ]
        
        for path in possible_paths:
            if path.exists():
                img_dir = path
                break
        
        if not img_dir or not img_dir.exists():
            print(f"\nWARNING: {split.upper()}: Not found (optional for test)")
            continue
        
        # Count images
        image_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpeg'))
        
        # Find labels directory
        if (img_dir.parent / 'labels').exists():
            lbl_dir = img_dir.parent / 'labels'
        else:
            lbl_dir = img_dir  # Sometimes labels are in same folder
        
        label_files = list(lbl_dir.glob('*.txt'))
        
        print(f"\n{split.upper()}:")
        print(f"  Images: {len(image_files)}")
        print(f"  Labels: {len(label_files)}")
        print(f"  Location: {img_dir}")
        
        # Check if images have corresponding labels
        missing_labels = 0
        for img in image_files[:10]:  # Check first 10
            label_path = lbl_dir / f"{img.stem}.txt"
            if not label_path.exists():
                missing_labels += 1
        
        if missing_labels > 0:
            print(f"  WARNING: {missing_labels}/10 sample images missing labels")
        else:
            print(f"  All sampled images have labels")
        
        split_info[split] = {
            'images': len(image_files),
            'labels': len(label_files),
            'path': img_dir
        }
    
    # Verify label format
    print("\n" + "-"*70)
    print("CHECKING LABEL FORMAT")
    print("-"*70)
    
    if 'train' in split_info and split_info['train']['labels'] > 0:
        train_lbl_dir = split_info['train']['path'].parent / 'labels'
        if not train_lbl_dir.exists():
            train_lbl_dir = split_info['train']['path']
        
        sample_labels = list(train_lbl_dir.glob('*.txt'))[:5]
        
        class_counts = defaultdict(int)
        
        for lbl_file in sample_labels:
            with open(lbl_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        class_counts[cls] += 1
                        
                        # Check if coordinates are normalized (0-1)
                        coords = [float(x) for x in parts[1:5]]
                        if any(x < 0 or x > 1 for x in coords):
                            print(f"\nWARNING: Non-normalized coordinates in {lbl_file.name}")
                            print(f"     Values: {coords}")
                            break
        
        print("\nSample label analysis (first 5 files):")
        for cls, count in sorted(class_counts.items()):
            class_name = config.get('names', [])[cls] if cls < len(config.get('names', [])) else f'Class {cls}'
            print(f"  Class {cls} ({class_name}): {count} instances")
    
    # Summary
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    
    total_images = sum(info['images'] for info in split_info.values())
    total_labels = sum(info['labels'] for info in split_info.values())
    
    print(f"\nTotal images: {total_images}")
    print(f"Total labels: {total_labels}")
    
    # Recommendations
    print("\n" + "-"*70)
    print("RECOMMENDATIONS")
    print("-"*70)
    
    if 'train' not in split_info or split_info['train']['images'] < 100:
        print("\nWARNING: Training set has fewer than 100 images")
        print("   Recommendation: Add more training data or use data augmentation")
    
    if 'valid' not in split_info:
        print("\nWARNING: No validation set found")
        print("   Recommendation: Split training data or add validation set")
    
    if total_images >= 500:
        print("\nDataset size is good (500+ images)")
    elif total_images >= 200:
        print("\nWARNING: Dataset is small but workable (200-500 images)")
    else:
        print("\nERROR: Dataset is very small (<200 images)")
        print("   Recommendation: Collect more data")
    
    print("\n" + "="*70)
    print("DONE")
    print("="*70)
    print("\nIf everything looks good, proceed to train_model.py")
    
    return True


if __name__ == "__main__":
    # Your dataset path
    DATASET_PATH = r"C:\Documents\Thesis\strawberry_detection\dataset"
    
    verify_dataset(DATASET_PATH)
    
    input("\nPress Enter to exit...")