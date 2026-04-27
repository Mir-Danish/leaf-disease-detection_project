import os
import argparse
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
from PIL import Image
try:
    from ultralytics import YOLO
except ImportError:
    print("'ultralytics' library not found. Please install it using: pip install ultralytics")
    YOLO = None

# ─────────────────────────────────────────────────────────────
#  Automatically detect current project directory
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
# ─────────────────────────────────────────────────────────────

OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.pkl")
MODEL_PATH = os.path.join(OUTPUT_DIR, "disease_classifier_finetuned.keras")

def load_metadata():
    """Loads the label mappings from Step 1."""
    if not os.path.exists(METADATA_PATH):
        print(f"Error: {METADATA_PATH} not found.")
        print("Please ensure you have completed setup (Step 1).")
        raise SystemExit(1)
    
    with open(METADATA_PATH, 'rb') as f:
        return pickle.load(f)

def predict_single_image(image_path):
    """Loads an image, and passes it to your trained AI model."""
    if not os.path.exists(image_path):
        print(f"Could not find image at: {image_path}")
        return
        
    print(f"1. Loading dictionary of plant diseases...")
    meta = load_metadata()
    idx_to_class = meta['idx_to_class']
    
    if not os.path.exists(MODEL_PATH):
        print(f"\nTrained model not found at {MODEL_PATH}")
        print("Please ensure you finished training your model.")
        raise SystemExit(1)
        
    print("2. Loading AI model...")
    classifier = load_model(MODEL_PATH)
    
    # Check input shape to decide workflow
    input_shape = classifier.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
        
    is_image_based = (len(input_shape) == 4)
    
    yolo_model = None
    feature_extractor = None
    
    if not is_image_based:
        print("   -> Detected Feature-based model. Loading ResNet feature extractor...")
        feature_extractor = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    else:
        print("   -> Detected Image-based model. Direct prediction enabled.")

    if YOLO is not None:
        try:
            # Load YOLOv8n (nano), it will download automatically the first time
            yolo_model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"Could not load YOLO model: {e}")

    print(f"3. Processing image '{os.path.basename(image_path)}'...")
    
    # Check with YOLO first
    if yolo_model is not None:
        print("   -> Running YOLO to detect main object...")
        results = yolo_model(image_path, verbose=False)
        boxes = results[0].boxes
        
        if len(boxes) > 0:
            # Find largest box
            largest_box = None
            max_area = 0
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    largest_box = [int(x1), int(y1), int(x2), int(y2)]
            
            x1, y1, x2, y2 = largest_box
            print(f"   -> YOLO detected object. Cropping to bounding box: {largest_box}")
            original_img = Image.open(image_path).convert('RGB')
            cropped_img = original_img.crop((x1, y1, x2, y2))
            img = cropped_img.resize((input_shape[1], input_shape[2]) if is_image_based else (224, 224))
        else:
            print("   -> YOLO did not detect any prominent objects. Using full image.")
            img = load_img(image_path, target_size=(input_shape[1], input_shape[2]) if is_image_based else (224, 224))
    else:
        img = load_img(image_path, target_size=(input_shape[1], input_shape[2]) if is_image_based else (224, 224))

    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) 
    img_array = preprocess_input(img_array)
    
    print("4. Classifying...")
    if is_image_based:
        predictions = classifier.predict(img_array, verbose=0)
    else:
        features = feature_extractor.predict(img_array, verbose=0)
        predictions = classifier.predict(features, verbose=0)
    
    predicted_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_idx] * 100
    predicted_class_name = idx_to_class[predicted_idx]
    
    clean_name = predicted_class_name.replace('___', ' - ').replace('_', ' ')
    
    print("\n" + "=" * 55)
    print("                      RESULT")
    print("=" * 55)
    print(f"  Image           : {os.path.basename(image_path)}")
    print(f"  Predicted Class : {clean_name}")
    print(f"  Confidence      : {confidence:.2f}%")
    print("=" * 55)
    
    print("\nTop 3 Possibilities:")
    top_3_indices = np.argsort(predictions[0])[::-1][:3]
    for i, idx in enumerate(top_3_indices):
        name = idx_to_class[idx].replace('___', ' - ').replace('_', ' ')
        conf = predictions[0][idx] * 100
        print(f"  {i+1}. {name} ({conf:.1f}%)")
    print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a plant leaf image.")
    parser.add_argument("image", type=str, nargs="?", default="", help="Path to the leaf image")
    args = parser.parse_args()
    
    target_img = args.image
    if not target_img:
        img_candidates = ['2.PNG', 'Capture.PNG']
        for cand in img_candidates:
            cand_path = os.path.join(PROJECT_DIR, cand)
            if os.path.exists(cand_path):
                target_img = cand_path
                break
                
    if not target_img:
        print("\nUsage: python inference.py path/to/image.jpg")
        raise SystemExit(1)
        
    predict_single_image(target_img)
