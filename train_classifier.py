import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
#  ✏️  Set your project directory
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
# ─────────────────────────────────────────────────────────────

OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

def load_data(split_name):
    feat_path = os.path.join(OUTPUT_DIR, f"{split_name}_features.npy")
    lbl_path  = os.path.join(OUTPUT_DIR, f"{split_name}_labels.npy")
    
    if not os.path.exists(feat_path) or not os.path.exists(lbl_path):
        return None, None
        
    print(f"Loading {split_name} data...")
    X = np.load(feat_path)
    y = np.load(lbl_path)
    return X, y

def plot_history(history, save_path):
    # Plot accuracy & loss for both training and validation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 3 — Train Final Classifier on Extracted Features")
    print("=" * 60)
    
    # 1. Load Data
    X_train, y_train = load_data("train")
    X_val, y_val = load_data("val")
    
    if X_train is None:
        print("Could not find training feature files. Did you run step2_extract_features.py?")
        raise SystemExit(1)
        
    print(f"\nTrain shapes: X={X_train.shape}, y={y_train.shape}")
    if X_val is not None:
        print(f"Val shapes:   X={X_val.shape}, y={y_val.shape}")
        
    # We find number of classes to set up output size in Neural Network
    num_classes = len(np.unique(y_train))
    print(f"Number of distinct classes to predict: {num_classes}")
    
    # 2. Build simple deep neural network
    print("\nBuilding Keras Model...")
    model = Sequential([
        Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.5), # prevent overfitting
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax') # Multi-class classification
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # 3. Setup Callbacks
    # We save the model using the .keras extension which is the standard in TF/Keras >= 3
    model_save_path = os.path.join(OUTPUT_DIR, "disease_classifier.keras")
    
    # Early stopping will stop training if the validation loss doesn't improve for 5 epochs
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint(model_save_path, monitor='val_loss', save_best_only=True, verbose=1)
    ]
    
    # 4. Train Model
    print("\nTraining Model...")
    if X_val is not None:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=64,
            callbacks=callbacks
        )
    else:
        history = model.fit(
            X_train, y_train,
            epochs=40,
            batch_size=64
        )
        model.save(model_save_path)
        
    # 5. Plot and wrap up!
    plot_history(history, os.path.join(OUTPUT_DIR, "training_history.png"))
    
    print("\n" + "=" * 60)
    print(f"Training complete!")
    print(f"Best model saved to: {model_save_path}")
    print("Next, you can write an inference script to classify new photos!")
    print("=" * 60)
