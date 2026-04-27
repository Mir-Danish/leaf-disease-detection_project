import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────────────────────
#  Project paths
# ─────────────────────────────────────────────────────────────
# Automatically detect current project directory
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.pkl")
MODEL_PATH = os.path.join(OUTPUT_DIR, "disease_classifier_finetuned.keras")

BATCH_SIZE = 32
IMAGE_SIZE = (224, 224)

def fix_path(path):
    """Fixes absolute paths in metadata if the project has been moved."""
    if os.path.exists(path):
        return path
    
    # Try to find the file relative to the current PROJECT_DIR
    for marker in ['PlantDoc-Dataset', 'PlantVillage']:
        if marker in path:
            relative_part = path.split(marker)[-1].lstrip('\\/')
            new_path = os.path.join(PROJECT_DIR, marker, relative_part)
            if os.path.exists(new_path):
                return new_path
    return path

def create_eval_dataset(img_paths, labels, target_size=(224, 224), batch_size=32):
    """Creates a memory-efficient tf.data pipeline for evaluation."""
    
    def generator():
        for p, l in zip(img_paths, labels):
            yield fix_path(p), l
    
    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(), dtype=tf.string),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        )
    )
    
    def process(file_path, label):
        img = tf.io.read_file(file_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, target_size)
        img = tf.cast(img, tf.float32)
        img = preprocess_input(img)
        return img, label
    
    AUTOTUNE = tf.data.AUTOTUNE
    ds = ds.map(process, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
    return ds

def main():
    print("=" * 60)
    print("  Evaluating Model on Validation Data")
    print("=" * 60)
    print(f"Project Directory: {PROJECT_DIR}")
    print(f"Model Path:        {MODEL_PATH}")

    # 1. Load metadata
    if not os.path.exists(METADATA_PATH):
        print(f"Error: {METADATA_PATH} not found.")
        raise SystemExit(1)
        
    with open(METADATA_PATH, 'rb') as f:
        meta = pickle.load(f)
    idx_to_class = meta['idx_to_class']
    
    # 2. Load model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Trained model not found at {MODEL_PATH}")
        raise SystemExit(1)
    
    print("Loading AI model...")
    with tf.device('/CPU:0'):
        model = load_model(MODEL_PATH)
    
    # Determine input type
    input_shape = model.input_shape
    print(f"Model Input Shape: {input_shape}")
    
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) == 4:  # e.g. (None, 224, 224, 3)
        print("Detected Image-based model.")
        test_paths = meta.get('X_test', [])
        test_labels = meta.get('y_test', [])
        
        if len(test_paths) == 0:
            print("No test images found. Falling back to validation set for evaluation...")
            test_paths = meta['X_val']
            test_labels = meta['y_val']
        
        num_samples = len(test_paths)
        print(f"Evaluating on {num_samples} images (batch_size={BATCH_SIZE})...")
        
        # Create memory-efficient streaming dataset
        eval_ds = create_eval_dataset(
            test_paths, test_labels,
            target_size=(input_shape[1], input_shape[2]),
            batch_size=BATCH_SIZE,
        )
        
        # Predict batch-by-batch (no OOM!)
        y_pred_all = []
        y_true_all = []
        
        total_batches = (num_samples + BATCH_SIZE - 1) // BATCH_SIZE
        for i, (images, labels) in enumerate(eval_ds):
            preds = model.predict(images, verbose=0)
            y_pred_all.extend(np.argmax(preds, axis=1))
            y_true_all.extend(labels.numpy())
            print(f"\r  Batch {i+1}/{total_batches} done", end="", flush=True)
        
        print()  # newline
        y_pred = np.array(y_pred_all)
        y_test = np.array(y_true_all)

    else:
        print("Detected Feature-based model. Loading extracted features...")
        feat_path = os.path.join(OUTPUT_DIR, "test_features.npy")
        lbl_path  = os.path.join(OUTPUT_DIR, "test_labels.npy")
        
        if not os.path.exists(feat_path):
            print(f"Error: Test features not found. Run extract_features.py first.")
            raise SystemExit(1)
            
        X_test = np.load(feat_path)
        y_test = np.load(lbl_path)
        predictions_prob = model.predict(X_test, verbose=1, batch_size=32)
        y_pred = np.argmax(predictions_prob, axis=1)

    print(f"Predictions complete: {len(y_test)} samples evaluated.")

    # 5. Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "=" * 60)
    print(f"  OVERALL TEST ACCURACY: {accuracy * 100:.2f}%")
    print("=" * 60 + "\n")
    
    # Get actual unique classes for the report
    unique_labels = np.unique(np.concatenate([y_test, y_pred]))
    target_names = [idx_to_class[i] for i in unique_labels]

    print("Detailed Classification Report:")
    report = classification_report(y_test, y_pred, target_names=target_names, labels=unique_labels)
    print(report)

    # 6. Generate Confusion Matrix Plot
    print("\nGenerating Confusion Matrix Plot...")
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix on Test Set')
    plt.ylabel('Actual Disease')
    plt.xlabel('Predicted Disease')
    plt.xticks(rotation=90)
    
    cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix chart to: {cm_path}")

if __name__ == "__main__":
    main()
