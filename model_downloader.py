"""
Model downloader for LeafAI.
Downloads the trained model and metadata from Hugging Face
if they are not already present locally.
"""

import os
import urllib.request

DEFAULT_HF_REPO_BASE = "https://huggingface.co/YOUR_USERNAME/leaf-disease-classifier/resolve/main"
HF_REPO_BASE = os.getenv("HF_MODEL_URL", DEFAULT_HF_REPO_BASE)

FILES_TO_DOWNLOAD = {
    "disease_classifier_finetuned.keras": "output/disease_classifier_finetuned.keras",
    "metadata.pkl": "output/metadata.pkl",
}


def download_file(url: str, dest: str) -> None:
    """Download a file from a URL to a local destination with progress."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  Downloading: {url}")
    print(f"  Destination: {dest}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb_down = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r  Progress: {pct:.1f}% ({mb_down:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()  # newline after progress


def ensure_models(project_dir: str) -> None:
    """
    Check each required model file. If missing locally,
    download it from the Hugging Face repository.
    """
    print("─" * 50)
    print("Checking model files...")

    repo_base = os.getenv("HF_MODEL_URL", HF_REPO_BASE).rstrip("/")

    for filename, local_rel_path in FILES_TO_DOWNLOAD.items():
        local_path = os.path.join(project_dir, local_rel_path)

        if os.path.exists(local_path):
            size_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f"  ✓ {filename} already exists ({size_mb:.1f} MB)")
        else:
            url = f"{repo_base}/{filename}"
            print(f"  ✗ {filename} not found — downloading from Hugging Face...")
            try:
                download_file(url, local_path)
                size_mb = os.path.getsize(local_path) / (1024 * 1024)
                print(f"  ✓ Downloaded {filename} ({size_mb:.1f} MB)")
            except Exception as e:
                print(f"  ✗ Failed to download {filename}: {e}")
                print(f"    The app will start without the model.")

    print("─" * 50)
