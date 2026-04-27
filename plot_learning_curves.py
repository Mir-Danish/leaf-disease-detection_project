import os
import pickle
import matplotlib.pyplot as plt


PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "fine_tune_history.pkl")
SAVE_PATH = os.path.join(OUTPUT_DIR, "fine_tuning_curves.png")

def plot_learning_curves(history_dict, save_path):
    """Generates a professional-looking learning curve for college reports."""
    
    # Extract data
    acc = history_dict.get('accuracy', [])
    val_acc = history_dict.get('val_accuracy', [])
    loss = history_dict.get('loss', [])
    val_loss = history_dict.get('val_loss', [])
    
    if not acc or not loss:
        print("Error: No accuracy or loss data found in history.")
        return

    epochs_range = range(1, len(acc) + 1)

    # Style configuration
    plt.style.use('seaborn-v0_8-muted') # Use a clean, modern style
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Deep Learning Model Performance - Fine-Tuning Phase', fontsize=18, fontweight='bold', y=1.05)

    # 1. Accuracy Plot
    ax1.plot(epochs_range, acc, label='Training Accuracy', color='#2c3e50', linewidth=2.5, marker='o', markersize=6)
    if val_acc:
        ax1.plot(epochs_range, val_acc, label='Validation Accuracy', color='#27ae60', linewidth=2.5, marker='s', markersize=6)
    
    ax1.set_title('Model Accuracy Progress', fontsize=14, pad=15)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Accuracy (0.0 - 1.0)', fontsize=12)
    ax1.legend(loc='lower right', frameon=True, shadow=True)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_ylim([0, 1.05])

    # 2. Loss Plot
    ax2.plot(epochs_range, loss, label='Training Loss', color='#c0392b', linewidth=2.5, marker='o', markersize=6)
    if val_loss:
        ax2.plot(epochs_range, val_loss, label='Validation Loss', color='#f39c12', linewidth=2.5, marker='s', markersize=6)
    
    ax2.set_title('Model Loss Progress (Error)', fontsize=14, pad=15)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Loss Value', fontsize=12)
    ax2.legend(loc='upper right', frameon=True, shadow=True)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # Final layout adjustments
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight') # High DPI for printing
    print(f"\n[SUCCESS] Professional Learning Curves saved to: {save_path}")
    plt.show()

def load_and_plot():
    print("=" * 60)
    print("  Learning Curve Generator")
    print("=" * 60)
    
    if not os.path.exists(HISTORY_PATH):
        print(f"\n[ERROR] History file not found at: {HISTORY_PATH}")
        print("Please run 'train_finetune.py' first to generate the history.")
        
        # Optional: Provide dummy data for preview
        choice = input("\nWould you like to generate a SAMPLE plot using dummy data for preview? (y/n): ")
        if choice.lower() == 'y':
            dummy_history = {
                'accuracy': [0.4, 0.6, 0.75, 0.82, 0.88, 0.92],
                'val_accuracy': [0.55, 0.72, 0.85, 0.90, 0.94, 0.96],
                'loss': [2.5, 1.8, 1.2, 0.8, 0.5, 0.3],
                'val_loss': [2.0, 1.1, 0.6, 0.3, 0.2, 0.15]
            }
            plot_learning_curves(dummy_history, os.path.join(OUTPUT_DIR, "SAMPLE_curves.png"))
        return

    print(f"Loading history from {HISTORY_PATH}...")
    with open(HISTORY_PATH, 'rb') as f:
        history = pickle.load(f)
    
    plot_learning_curves(history, SAVE_PATH)

if __name__ == "__main__":
    load_and_plot()
