
import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
#  ✏️  Set your project directory (Already set for Danish)
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
# ─────────────────────────────────────────────────────────────

OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.pkl")

def load_metadata():
    if not os.path.exists(METADATA_PATH):
        print(f"Could not find {METADATA_PATH}. Did you run step1_preprocess.py?")
        raise SystemExit(1)
        
    print(f"Loading metadata from {METADATA_PATH} ...")
    with open(METADATA_PATH, 'rb') as f:
        meta = pickle.load(f)
    print("Metadata loaded.\n")
    return meta

def extract_features_for_split(model, img_paths, labels, split_name, batch_size=32):
    if not img_paths or len(img_paths) == 0:
        print(f"Skipping '{split_name}' (no images to process).\n")
        return
        
    print(f"Extracting features for '{split_name}' ({len(img_paths)} images) ...")
    
    features = []
    
    # We load standard sizes directly and run them through ResNet
    # tqdm will give us a nice progress bar
    for i in tqdm(range(0, len(img_paths), batch_size), desc=f" {split_name.capitalize()} Batches"):
        batch_paths = img_paths[i:i + batch_size]
        batch_imgs = []
        
        for p in batch_paths:
            # ResNet50 expects 224x224 RGB inputs
            try:
                img = load_img(p, target_size=(224, 224))
                x = img_to_array(img)
                batch_imgs.append(x)
            except Exception as e:
                print(f"Error loading {p}: {e}")
            
        if not batch_imgs:
            continue
            
        batch_imgs = np.array(batch_imgs)
        # ResNet50 specific preprocessing (subtracts ImageNet mean)
        batch_imgs = preprocess_input(batch_imgs)
        
        # verbose=0 to hide predict's default progress bar, since we use tqdm
        batch_features = model.predict(batch_imgs, verbose=0)
        features.append(batch_features)
        
    features = np.vstack(features)
    labels = np.array(labels)
    
    print(f"Extracted shape: {features.shape}")
    
    feat_path = os.path.join(OUTPUT_DIR, f"{split_name}_features.npy")
    lbl_path  = os.path.join(OUTPUT_DIR, f"{split_name}_labels.npy")
    
    np.save(feat_path, features)
    np.save(lbl_path, labels)
    print(f"Saved arrays to {feat_path} and {lbl_path}\n")

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 2 — Feature Extraction with ResNet50")
    print("=" * 60)
    
    # 1. Load the metadata dictionary we generated in step 1
    meta = load_metadata()
    
    # 2. Load pre-trained ResNet50
    # include_top=False strips off the original 1000-class ImageNet classifier
    # pooling='avg' computes Global Average Pooling on the final convolutional layer, yielding a 1D vector of size 2048
    print("Loading pre-trained ResNet50 model ...")
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    print("Model loaded.\n")
    
    # 3. Extract and save
    print("=" * 60)
    print("  Starting Batch Feature Extraction ...")
    print("=" * 60)
    extract_features_for_split(base_model, meta['X_train'], meta['y_train'], "train")
    extract_features_for_split(base_model, meta['X_val'], meta['y_val'], "val")
    extract_features_for_split(base_model, meta['X_test'], meta['y_test'], "test")
    
    print("=" * 60)
    print("Phase 2 complete!")
    print("Run step3_train_classifier.py next")
    print("=" * 60)
