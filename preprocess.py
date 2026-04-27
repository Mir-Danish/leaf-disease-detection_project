import os
import random
import pickle
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image
from tqdm import tqdm


PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))


PLANTVILLAGE_DIR = os.path.join(PROJECT_DIR, "PlantVillage")
OUTPUT_DIR       = os.path.join(PROJECT_DIR, "output")

IMAGE_SIZE   = (224, 224)   # required by ResNet50
RANDOM_SEED  = 42
VALID_EXT    = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def get_split_dirs(split_name):
    dirs = []
    # Only use PlantVillage dataset
    path = os.path.join(PLANTVILLAGE_DIR, split_name)
    if os.path.isdir(path):
        dirs.append(path)
    return dirs


# -- 1. Verify folder structure --------------------------------

def verify_structure():
    print("=" * 60)
    print("  STEP 1 - Verifying folder structure")
    print("=" * 60)

    train_dirs = get_split_dirs("train")
    if not train_dirs:
        print("\n No 'train' folder found in the PlantVillage directory.")
        print(f"Check that PROJECT_DIR is set correctly: {PROJECT_DIR}")
        raise SystemExit(1)
        
    print("Found training directories:")
    for d in train_dirs: print(f"     - {d}")

    val_dirs = get_split_dirs("val")
    if not val_dirs:
        print("No 'val' folder found. Validation set will be empty.")
    else:
        print("Found validation directories:")
        for d in val_dirs: print(f"     - {d}")
        
    test_dirs = get_split_dirs("test")
    if not test_dirs:
        print("No 'test' folder found. Test set will be empty.")
    else:
        print("Found test directories:")
        for d in test_dirs: print(f"     - {d}")

    print()
    return True


# -- 2. Collect image paths + labels from one split ------------

def collect_split(split_dirs, class_to_idx):
    paths, labels = [], []

    for s_dir in split_dirs:
        split_dir  = Path(s_dir)
        if not split_dir.exists():
            continue

        classes_found = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])

        for cls in classes_found:
            if cls not in class_to_idx:
                continue
            cls_path = split_dir / cls
            for fname in cls_path.iterdir():
                if fname.suffix in VALID_EXT:
                    paths.append(str(fname))
                    labels.append(class_to_idx[cls])

    return paths, labels


def collect_all_splits():
    print("=" * 60)
    print("  Scanning all splits ...")
    print("=" * 60)

    # Build class list from train (master reference)
    train_dirs = get_split_dirs("train")
    classes_set = set()
    for d in train_dirs:
        classes_set.update([p.name for p in Path(d).iterdir() if p.is_dir()])
        
    classes = sorted(list(classes_set))
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    idx_to_class = {i: cls for cls, i in class_to_idx.items()}

    X_train, y_train = collect_split(train_dirs, class_to_idx)
    X_val,   y_val   = collect_split(get_split_dirs("val"), class_to_idx)
    X_test,  y_test  = collect_split(get_split_dirs("test"), class_to_idx)

    total = len(X_train) + len(X_val) + len(X_test)
    print(f"\n  Classes : {len(classes)}")
    print(f"  Train   : {len(X_train):>6} images")
    print(f"  Val     : {len(X_val):>6} images")
    print(f"  Test    : {len(X_test):>6} images")
    print(f"  Total   : {total:>6} images\n")

    return (X_train, y_train, X_val, y_val, X_test, y_test,
            classes, class_to_idx, idx_to_class)


# -- 3. Class distribution chart -------------------------------

def plot_class_distribution(classes, X_train, y_train, X_val, y_val, X_test, y_test):
    print("=" * 60)
    print("  Generating class distribution chart ...")
    print("=" * 60)

    from collections import Counter
    train_counts = Counter(y_train)
    val_counts   = Counter(y_val)
    test_counts  = Counter(y_test)

    x        = np.arange(len(classes))
    tr_vals  = [train_counts[i] for i in range(len(classes))]
    va_vals  = [val_counts[i]   for i in range(len(classes))]
    te_vals  = [test_counts[i]  for i in range(len(classes))]
    width    = 0.28

    fig, ax = plt.subplots(figsize=(20, 6))
    ax.bar(x - width, tr_vals, width, label='Train', color='#3498db', alpha=0.85)
    ax.bar(x,         va_vals, width, label='Val',   color='#2ecc71', alpha=0.85)
    ax.bar(x + width, te_vals, width, label='Test',  color='#e74c3c', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=90, fontsize=6.5)
    ax.set_ylabel('Number of images')
    ax.set_title('PlantVillage - Images per class per split')
    ax.legend()

    plt.tight_layout()
    out_path = Path(OUTPUT_DIR) / 'class_distribution.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved -> {out_path}\n")


# -- 4. Sample image preview -----------------------------------

def preview_samples(classes, n=6):
    print("=" * 60)
    print("  Saving sample image preview ...")
    print("=" * 60)

    sample_classes = random.sample(classes, min(n, len(classes)))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    train_dirs = [Path(d) for d in get_split_dirs("train")]

    for i, cls in enumerate(sample_classes):
        img_file = None
        for t_dir in train_dirs:
            cls_path = t_dir / cls
            if cls_path.exists() and list(cls_path.iterdir()):
                img_file = random.choice([f for f in cls_path.iterdir() if f.suffix in VALID_EXT])
                if img_file:
                    break
        if img_file:
            img      = Image.open(img_file).convert('RGB')
            axes[i].imshow(img)
            label = cls.replace('___', ' - ').replace('_', ' ')
            axes[i].set_title(label[:30], fontsize=8)
            axes[i].axis('off')

    plt.suptitle('Sample images - train set', fontsize=13)
    plt.tight_layout()
    out_path = Path(OUTPUT_DIR) / 'sample_images.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved -> {out_path}\n")


# ── 5. Preprocessing function ─────────────────────────────────

def preprocess_image(img_path, target_size=IMAGE_SIZE):
    """
    Load -> BGR to RGB -> resize to 224x224 -> normalize to [0, 1].
    Returns float32 numpy array shape (224, 224, 3), or None on failure.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    return img


# -- 6. Augmentation function (train only) ---------------------

def augment_image(img):
    """
    Random horizontal/vertical flip, 90 deg rotation, brightness jitter +/- 20%,
    random zoom, random cropping, Gaussian blur, and contrast changes.
    Input/output: float32 numpy array in [0, 1].
    """
    h, w = img.shape[:2]

    # 1. Random Flips
    if random.random() > 0.5:
        img = np.fliplr(img)
    if random.random() > 0.5:
        img = np.flipud(img)

    # 2. Random 90° Rotations
    k = random.randint(0, 3)
    img = np.rot90(img, k)

    # 3. Random Zoom & Crop (Simulate real-world scale variation)
    if random.random() > 0.5:
        # Zoom factor between 1.1 and 1.4
        zoom_factor = random.uniform(1.1, 1.4)
        new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
        img_resized = cv2.resize(img, (new_w, new_h))
        
        # Random Crop back to original (h, w)
        start_y = random.randint(0, new_h - h)
        start_x = random.randint(0, new_w - w)
        img = img_resized[start_y:start_y+h, start_x:start_x+w]

    # 4. Random Gaussian Blur (Simulate out-of-focus or motion blur)
    if random.random() > 0.3:
        kernel_size = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    # 5. Brightness & Contrast Changes
    # Brightness jitter ±20%
    brightness_factor = 1.0 + random.uniform(-0.2, 0.2)
    img = img * brightness_factor
    
    # Contrast adjustment
    if random.random() > 0.5:
        contrast_factor = random.uniform(0.7, 1.3)
        mean = np.mean(img)
        img = (img - mean) * contrast_factor + mean

    # Final clip to ensure [0, 1] range
    img = np.clip(img, 0.0, 1.0)
    return img.astype(np.float32)


# -- 7. Verify preprocessing on a real image -------------------

def verify_preprocessing(X_train, y_train, idx_to_class):
    print("=" * 60)
    print("  Verifying preprocessing on a sample image ...")
    print("=" * 60)

    img_path = X_train[0]
    img      = preprocess_image(img_path)

    print(f"  File              : {Path(img_path).name}")
    print(f"  Class             : {idx_to_class[y_train[0]]}")
    print(f"  Shape after resize: {img.shape}   <- should be (224, 224, 3)")
    print(f"  dtype             : {img.dtype}    <- should be float32")
    print(f"  Pixel range       : [{img.min():.3f}, {img.max():.3f}]  <- should be [0, 1]")

    aug = augment_image(img.copy())
    print(f"\n  Augmented shape   : {aug.shape}")
    print(f"  Augmented range   : [{aug.min():.3f}, {aug.max():.3f}]")
    print(f"Preprocessing OK\n")


# -- 8. Save metadata ------------------------------------------

def save_metadata(X_train, y_train, X_val, y_val, X_test, y_test,
                  classes, class_to_idx, idx_to_class):
    print("=" * 60)
    print("  Saving metadata.pkl ...")
    print("=" * 60)

    metadata = {
        'X_train'     : X_train,
        'y_train'     : y_train,
        'X_val'       : X_val,
        'y_val'       : y_val,
        'X_test'      : X_test,
        'y_test'      : y_test,
        'classes'     : classes,
        'class_to_idx': class_to_idx,
        'idx_to_class': idx_to_class,
        'image_size'  : IMAGE_SIZE,
        'dataset_dir' : PROJECT_DIR,
        'output_dir'  : OUTPUT_DIR,
    }

    out_path = Path(OUTPUT_DIR) / 'metadata.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(metadata, f)

    print(f"Saved -> {out_path}")
    print(f"\n  Load in Phase 2 with:")
    print(f"    import pickle")
    print(f"    meta = pickle.load(open(r'{out_path}', 'rb'))\n")


# -- Main ------------------------------------------------------

if __name__ == "__main__":
    # Create output folder
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Run all steps
    verify_structure()

    (X_train, y_train, X_val, y_val, X_test, y_test,
     classes, class_to_idx, idx_to_class) = collect_all_splits()

    plot_class_distribution(classes, X_train, y_train, X_val, y_val, X_test, y_test)
    preview_samples(classes)
    verify_preprocessing(X_train, y_train, idx_to_class)
    save_metadata(X_train, y_train, X_val, y_val, X_test, y_test,
                  classes, class_to_idx, idx_to_class)

    print("=" * 60)
    print("Phase 1 complete!")
    print("Run step2_extract_features.py next")
    print("=" * 60)
