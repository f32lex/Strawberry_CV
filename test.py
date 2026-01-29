from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(r"C:\Documents\Thesis\strawberry_detection")
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

CONFIDENCE_THRESHOLD = 0.80
SAVE_RESULTS = True

def test_on_image(image_path, model, save=True):
    """
    Test model on a single image
    
    Args:
        image_path: Path to image file
        model: Loaded YOLO model
        save: Whether to save annotated image
    """
    print(f"\nTesting on: {image_path}")
    
    results = model.predict(
        source=str(image_path),
        conf=CONFIDENCE_THRESHOLD,
        save=save,
        project=str(PROJECT_ROOT / "test_results"),
        name="predictions"
    )
    
    for r in results:
        boxes = r.boxes
        
        print(f"\nDetections: {len(boxes)}")
        
        for i, box in enumerate(boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls]
            
            print(f"  {i+1}. {class_name}: {conf:.3f}")
    
    if save:
        print(f"\nResults saved to: {PROJECT_ROOT / 'test_results' / 'predictions'}")
    
    return results


def test_on_folder(folder_path, model):
    """
    Test model on all images in a folder
    
    Args:
        folder_path: Path to folder with images
        model: Loaded YOLO model
    """
    folder = Path(folder_path)
    
    # Get images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    images = []
    for ext in image_extensions:
        images.extend(folder.glob(ext))
    
    if not images:
        print(f"No images found in {folder}")
        return
    
    print(f"\nFound {len(images)} images")
    print("Processing...")
    
    results = model.predict(
        source=str(folder),
        conf=CONFIDENCE_THRESHOLD,
        save=True,
        project=str(PROJECT_ROOT / "test_results"),
        name="batch_predictions"
    )
    
    # Summary
    total_detections = sum(len(r.boxes) for r in results)
    print(f"\nProcessed {len(images)} images")
    print(f"Total detections: {total_detections}")
    print(f"Results saved to: {PROJECT_ROOT / 'test_results' / 'batch_predictions'}")


def test_on_webcam(model, camera_id=0):
    """
    Test model on webcam (press 'q' to quit)
    
    Args:
        model: Loaded YOLO model
        camera_id: Camera device ID
    """
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Cannot open camera {camera_id}")
        return
    
    print("\nWebcam testing started")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )
        
        # Get annotated frame
        annotated = results[0].plot()
        
        # Count detections
        ripe = sum(1 for box in results[0].boxes if int(box.cls[0]) == 0)
        unripe = sum(1 for box in results[0].boxes if int(box.cls[0]) == 1)
        
        cv2.putText(annotated, f"Ripe: {ripe} | Unripe: {unripe}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Strawberry Detection Test', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam test complete")


def interactive_test():
    """Interactive testing menu"""
    
    print("\n" + "="*70)
    print("MODEL TESTING INTERFACE")
    print("="*70)
    
    if not MODEL_PATH.exists():
        print(f"\nERROR: Model not found at {MODEL_PATH}")
        print("   Train the model first using train_model.py")
        return
    
    print(f"\nLoading model from: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    print("Model loaded successfully")
    
    print(f"\nModel Info:")
    print(f"  Classes: {model.names}")
    print(f"  Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    
    while True:
        print("\n" + "="*70)
        print("TEST OPTIONS")
        print("="*70)
        print("\n1. Test on single image")
        print("2. Test on folder of images")
        print("3. Test on webcam (live)")
        print("4. Test on test dataset")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == '1':
            img_path = input("\nEnter image path: ").strip().strip('"')
            if Path(img_path).exists():
                test_on_image(img_path, model)
            else:
                print(f"File not found: {img_path}")
        
        elif choice == '2':
            folder_path = input("\nEnter folder path: ").strip().strip('"')
            if Path(folder_path).exists():
                test_on_folder(folder_path, model)
            else:
                print(f"Folder not found: {folder_path}")
        
        elif choice == '3':
            cam_id = input("\nEnter camera ID (0 for default): ").strip()
            cam_id = int(cam_id) if cam_id else 0
            test_on_webcam(model, cam_id)
        
        elif choice == '4':
            test_dir = PROJECT_ROOT / "dataset" / "test" / "images"
            if not test_dir.exists():
                test_dir = PROJECT_ROOT / "dataset" / "valid" / "images"
            
            if test_dir.exists():
                test_on_folder(test_dir, model)
            else:
                print("Test dataset not found")
        
        elif choice == '5':
            print("\nExiting...")
            break
        
        else:
            print("Invalid option")


# Test

def quick_test():
    """Quick test on validation set"""
    
    print("\n" + "="*70)
    print("QUICK MODEL TEST")
    print("="*70)
    
    if not MODEL_PATH.exists():
        print(f"\nModel not found: {MODEL_PATH}")
        print("   Train the model first!")
        return
    
    print(f"\nLoading model...")
    model = YOLO(str(MODEL_PATH))
    
    # Test on validation set
    print("\nRunning validation...")
    metrics = model.val()
    
    print("\n" + "-"*70)
    print("RESULTS")
    print("-"*70)
    print(f"\nmAP@0.5:    {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"mAP@0.5-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    print(f"Precision:  {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    print(f"Recall:     {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")
    
    if metrics.box.map50 >= CONFIDENCE_THRESHOLD:
        print(f"\nModel meets target ({metrics.box.map50:.3f} ≥ {CONFIDENCE_THRESHOLD})")
    else:
        print(f"\nWARNING: Model below target ({metrics.box.map50:.3f} < {CONFIDENCE_THRESHOLD})")


# Main

if __name__ == "__main__":
    
    print("\n*"*70)
    print("*" + " "*68 + "*")
    print("*" + "MODEL TESTING".center(68) + "*")
    print("*" + " "*68 + "*")
    print("*"*70)
    
    print("\nWhat would you like to do?")
    print("1. Quick validation test")
    print("2. Interactive testing")
    
    mode = input("\nSelect (1 or 2): ").strip()
    
    if mode == '1':
        quick_test()
    else:
        interactive_test()
    
    input("\nPress Enter to exit...")