# LeafLens AI — Plant Leaf Disease Detection

A FastAPI web application powered by TensorFlow (ResNet50) and optional YOLOv8 leaf cropping to detect plant leaf diseases from uploaded images, display confidence scores and top-3 predictions, provide prevention tips, and track user scan history and analytics in MongoDB.

---

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Step-by-Step Installation (Local Setup)](#step-by-step-installation-local-setup)
- [Running with Docker (Optional)](#running-with-docker-optional)
- [CLI Single-Image Inference (Optional)](#cli-single-image-inference-optional)
- [Training & Evaluation Scripts (Optional)](#training--evaluation-scripts-optional)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Features

- **AI Leaf Disease Classification**: Fine-tuned TensorFlow/Keras classifier (`disease_classifier_finetuned.keras`) with automatic model download on first startup.
- **Optional YOLOv8 Leaf Cropping**: Automatically crops around detected objects before classification if `ultralytics` and `yolov8n.pt` are available.
- **Disease Knowledge Base**: Stores descriptions, severity levels, and prevention recommendations in MongoDB (`seed_diseases.py` + `disease_knowledge.json`).
- **User Accounts & Scan History**: JWT cookie-based authentication (`/api/signup`, `/api/login`, `/api/logout`) with per-user scan history (`/api/history`) and summary analytics (`/api/history/stats`).

---

## Prerequisites

Before installing, make sure you have the following installed on your machine:

1. **Git** — [Download Git](https://git-scm.com/downloads)
2. **Python 3.10** — [Download Python 3.10](https://www.python.org/downloads/)
   > **Important:** `requirements.txt` pins `tensorflow-cpu==2.13.0` and `numpy<2.0`, which target **Python 3.10** (compatible with Python 3.8–3.11; Python 3.12+ is not supported by TensorFlow 2.13).
3. **MongoDB** (choose one):
   - **Local MongoDB Community Server** ([Download](https://www.mongodb.com/try/download/community)) running on `mongodb://localhost:27017`, **or**
   - **MongoDB Atlas** free cloud cluster ([Sign up](https://www.mongodb.com/atlas)) to get a `mongodb+srv://...` connection string.
4. *(Optional)* **Docker** — if you prefer running the containerized app via `Dockerfile`.

---

## Step-by-Step Installation (Local Setup)

### Step 1: Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/Mir-Danish/leaf-disease-detection_project.git
cd leaf-disease-detection_project
```

*(Or download the repository ZIP from GitHub, extract it, and `cd` into the project folder.)*

---

### Step 2: Create and Activate a Python 3.10 Virtual Environment

**Windows (PowerShell):**

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use Command Prompt (`venv\Scripts\activate.bat`).

**macOS / Linux:**

```bash
python3.10 -m venv venv
source venv/bin/activate
```

Verify the Python version inside the activated environment:

```bash
python --version
```

---

### Step 3: Upgrade `pip` and Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* If you want **YOLOv8 leaf detection/cropping** enabled, also install `ultralytics`:

```bash
pip install ultralytics
```

---

### Step 4: Create the `.env` Configuration File

The `.env` file is excluded from Git, so copy the provided `.env.example` template to `.env` in the root of the project (`leaf-disease-detection_project/.env`) and update the values:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Example `.env` contents:

```env
MONGODB_URI=mongodb://localhost:27017
DB_NAME=leafai
JWT_SECRET=replace-this-with-a-long-random-secret-key
HF_MODEL_URL=https://huggingface.co/Danish66/leaf-disease-classifier/resolve/main
PORT=8000
```

**Variable reference:**

| Variable | Description | Default / Example |
| :--- | :--- | :--- |
| `MONGODB_URI` | Local MongoDB or MongoDB Atlas connection string | `mongodb://localhost:27017` |
| `DB_NAME` | MongoDB database name | `leafai` |
| `JWT_SECRET` | Secret key used to sign login JWT cookies | Any long random string |
| `HF_MODEL_URL` | Base URL where `disease_classifier_finetuned.keras` and `metadata.pkl` are hosted | `https://huggingface.co/Danish66/leaf-disease-classifier/resolve/main` |
| `PORT` | Port the web server listens on | `8000` |

> If you are using **MongoDB Atlas**, replace `MONGODB_URI` with your Atlas connection string (for example: `mongodb+srv://<username>:<password>@<cluster>.mongodb.net/leafai`) and ensure your IP address is allowed in Atlas **Network Access**.

---

### Step 5: Seed the Disease Knowledge Base in MongoDB

Make sure MongoDB is running (or your Atlas URI is set in `.env`), then run:

```bash
python seed_diseases.py
```

This loads disease descriptions, severity levels, and prevention tips from `disease_knowledge.json` into the `diseases` collection in MongoDB (safe to re-run; it upserts records without duplicating them).

---

### Step 6: Start the Web Application

Run the FastAPI server using either command:

```bash
python app.py
```

Or directly with `uvicorn`:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

**What happens on first startup:**
- `model_downloader.py` checks `output/` for `disease_classifier_finetuned.keras` and `metadata.pkl`.
- If they are missing, it automatically downloads them from `HF_MODEL_URL` into `output/`.
- TensorFlow loads the classifier, and the server connects to MongoDB.

Once startup completes, open your browser and go to:

- **App UI:** [http://localhost:8000](http://localhost:8000)
- **API Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Running with Docker (Optional)

If you have Docker installed and your `.env` file configured:

1. Build the image:

   ```bash
   docker build -t leaflens-ai .
   ```

2. Run the container:

   ```bash
   docker run --env-file .env -p 8000:8000 leaflens-ai
   ```

3. Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## CLI Single-Image Inference (Optional)

After the model files exist in `output/` (downloaded automatically on first app run, or trained locally), you can classify a single leaf image from the command line:

```bash
python inference.py path/to/leaf_image.jpg
```

---

## Training & Evaluation Scripts (Optional)

You do **not** need to run these to use the web app, because the pre-trained model downloads automatically. If you want to retrain or evaluate the model yourself using the `PlantVillage` dataset:

1. Set up the Conda environment from `environment.yml` (and install `seaborn` if running `evaluate_model.py`):

   ```bash
   conda env create -f environment.yml
   conda activate leaf_disease
   pip install seaborn
   ```

2. Place the `PlantVillage` dataset folder in the project root, then run the pipeline scripts as needed:
   - `python preprocess.py` — validates dataset folders and creates `output/metadata.pkl`
   - `python extract_features.py` — extracts ResNet50 features (`output/*_features.npy`, `output/*_labels.npy`)
   - `python train_classifier.py` — trains the feature-based classifier head
   - `python train_finetune.py` — fine-tunes ResNet50 end-to-end and saves `output/disease_classifier_finetuned.keras`
   - `python evaluate_model.py` — evaluates the model and generates metrics/confusion matrix
   - `python plot_learning_curves.py` — plots fine-tuning accuracy/loss curves

---

## Project Structure

```text
leaf-disease-detection_project/
├── app.py                     # FastAPI web server, auth, history & prediction endpoints
├── auth.py                    # Password hashing (bcrypt) & JWT token helpers
├── model_downloader.py        # Auto-downloads model & metadata from Hugging Face
├── seed_diseases.py           # Seeds MongoDB with disease_knowledge.json
├── disease_knowledge.json     # Disease descriptions, severity & prevention tips
├── inference.py               # CLI script for single-image prediction
├── preprocess.py              # Dataset preprocessing & metadata generation
├── extract_features.py        # ResNet50 feature extraction script
├── train_classifier.py        # Classifier head training script
├── train_finetune.py          # End-to-end ResNet50 fine-tuning script
├── evaluate_model.py          # Model evaluation & confusion matrix script
├── plot_learning_curves.py    # Training curve plotting utility
├── templates/                 # Jinja2 HTML templates (index.html, login.html, signup.html)
├── static/                    # Frontend CSS and JavaScript (style.css, script.js)
├── output/                    # Created automatically; stores downloaded/trained model files
├── requirements.txt           # Python dependencies for the web app
├── environment.yml            # Conda environment for training/notebooks
├── .env.example               # Example environment variables template
├── Dockerfile                 # Container definition (Python 3.10-slim)
└── render.yaml                # Render deployment configuration
```

---

## Troubleshooting

- **`tensorflow-cpu==2.13.0` fails to install:** Check `python --version`. You must use **Python 3.10** (or 3.8–3.11); TensorFlow 2.13 does not provide wheels for Python 3.12+.
- **Model not loaded / download failed on startup:** Verify `HF_MODEL_URL` in `.env` is reachable and set to `https://huggingface.co/Danish66/leaf-disease-classifier/resolve/main`. You can also manually place `disease_classifier_finetuned.keras` and `metadata.pkl` inside the `output/` folder.
- **MongoDB connection warning on startup:** Make sure your local MongoDB service is running (or your Atlas `MONGODB_URI` is valid and your IP is whitelisted). The prediction endpoint still runs without MongoDB, but login, signup, and scan history require MongoDB.
- **Missing prevention tips for predictions:** Run `python seed_diseases.py` once so the `diseases` collection in MongoDB is populated.
