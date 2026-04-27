import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt


PROJECT_DIR     = os.path.abspath(os.path.dirname(__file__))
OUTPUT_DIR      = os.path.join(PROJECT_DIR, "output")
METADATA_PATH   = os.path.join(OUTPUT_DIR, "metadata.pkl")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "disease_classifier_finetuned.keras")

PLANTVILLAGE_DIR = os.path.join(PROJECT_DIR, "PlantVillage")
TRAIN_DIR        = os.path.join(PLANTVILLAGE_DIR, "train")
VAL_DIR          = os.path.join(PLANTVILLAGE_DIR, "val")

BATCH_SIZE    = 32
EPOCHS        = 30
LEARNING_RATE = 1e-4
IMAGE_SIZE    = (224, 224)

# GPU Memory Growth — prevents OOM crashes
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"GPU(s) detected: {[g.name for g in gpus]}")
else:
    print("No GPU detected — running on CPU.")


print(f"\nProject Dir : {PROJECT_DIR}")
if not os.path.exists(METADATA_PATH):
    print(f"Error: {METADATA_PATH} not found. Run preprocess.py first.")
    raise SystemExit(1)

with open(METADATA_PATH, 'rb') as f:
    meta = pickle.load(f)

num_classes = len(meta['classes'])
class_names = meta['classes']
print(f"Num Classes : {num_classes}")


print("\nInitializing Data Pipelines...")


def train_path_generator():
    paths = np.array(meta['X_train'])
    labels = np.array(meta['y_train'])
    while True:
        indices = np.arange(len(paths))
        np.random.shuffle(indices)
        for i in indices:
            yield paths[i], labels[i]

def val_path_generator():
    paths = np.array(meta['X_val'])
    labels = np.array(meta['y_val'])
    for p, l in zip(paths, labels):
        yield p, l

train_ds = tf.data.Dataset.from_generator(
    train_path_generator,
    output_signature=(tf.TensorSpec(shape=(), dtype=tf.string), tf.TensorSpec(shape=(), dtype=tf.int32))
)

val_ds = tf.data.Dataset.from_generator(
    val_path_generator,
    output_signature=(tf.TensorSpec(shape=(), dtype=tf.string), tf.TensorSpec(shape=(), dtype=tf.int32))
)

# Apply preprocessing and optimization
AUTOTUNE = tf.data.AUTOTUNE

def process_train_path(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)
    
    # Native tf.image augmentations (bypasses DirectML Keras layer bugs)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.2)
    img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
    
    img = preprocess_input(img)
    return img, label

def process_val_path(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)
    img = preprocess_input(img)
    return img, label

# Map runs in parallel threads
train_ds = train_ds.map(process_train_path, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)
val_ds = val_ds.map(process_val_path, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)

# Calculate steps manually since train_ds is infinite
train_steps = len(meta['X_train']) // BATCH_SIZE
val_steps = len(meta['X_val']) // BATCH_SIZE

# -------------------------------------------------------------
#  3. Build Model (Fine-Tuning ResNet50)
# -------------------------------------------------------------
print("Building ResNet50 Fine-Tuning Model...")

# Force model weight initialization on CPU to bypass DirectML RNG bugs
with tf.device('/CPU:0'):
    # Base model with pre-trained ImageNet weights
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )

    # Freeze first 140 layers, fine-tune last 35
    for layer in base_model.layers[:140]:
        layer.trainable = False
    for layer in base_model.layers[140:]:
        layer.trainable = True

    # Build the final model
    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = base_model(inputs)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=output)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

trainable_count = sum(1 for l in model.layers if l.trainable)
print(f"Trainable layers: {trainable_count}")


callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1),
]


print("\nStarting Fine-Tuning Training...")
print("Using parallel file reading + GPU augmentation pipeline.\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    steps_per_epoch=train_steps,
    validation_steps=val_steps,
    callbacks=callbacks,
)

# -------------------------------------------------------------
#  6. Save History & Plot
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("Training Complete!")

history_save_path = os.path.join(OUTPUT_DIR, "fine_tune_history.pkl")
with open(history_save_path, 'wb') as f:
    pickle.dump(history.history, f)
print(f"Saved training history -> {history_save_path}")

# Plot learning curves
acc      = history.history['accuracy']
val_acc  = history.history.get('val_accuracy', [])
loss     = history.history['loss']
val_loss = history.history.get('val_loss', [])
epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Train Acc', color='#3498db', lw=2, marker='o', markersize=4)
if val_acc:
    plt.plot(epochs_range, val_acc, label='Val Acc', color='#2ecc71', lw=2, marker='s', markersize=4)
plt.title('Model Accuracy', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Train Loss', color='#e74c3c', lw=2, marker='o', markersize=4)
if val_loss:
    plt.plot(epochs_range, val_loss, label='Val Loss', color='#f1c40f', lw=2, marker='s', markersize=4)
plt.title('Model Loss', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "fine_tuning_curves.png")
plt.savefig(plot_path, dpi=150)
plt.close()

print(f"Learning curves saved -> {plot_path}")
print(f"Best model saved to: {MODEL_SAVE_PATH}")
print("=" * 60)
