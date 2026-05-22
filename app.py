import os
import pickle
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, Request, Response, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from PIL import Image
from pydantic import BaseModel, EmailStr
import io
import motor.motor_asyncio
from datetime import datetime, timezone
from dotenv import load_dotenv

from auth import hash_password, verify_password, create_access_token, decode_access_token
from model_downloader import ensure_models

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# ─────────────────────────────────────────────────────────────
#  Load environment variables
# ─────────────────────────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.pkl")
MODEL_PATH = os.path.join(OUTPUT_DIR, "disease_classifier_finetuned.keras")
STATIC_DIR = os.path.join(PROJECT_DIR, "static")
TEMPLATES_DIR = os.path.join(PROJECT_DIR, "templates")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "leafai")

# Create directories if they don't exist
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="Leaf Disease Detection API")

# Serve static files and templates
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ─────────────────────────────────────────────────────────────
#  MongoDB Connection
# ─────────────────────────────────────────────────────────────
client = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URI)
db = client[DB_NAME]
users_collection = db["users"]
predictions_collection = db["predictions"]
diseases_collection = db["diseases"]

# ─────────────────────────────────────────────────────────────
#  Pydantic Models (Request Bodies)
# ─────────────────────────────────────────────────────────────
class SignupRequest(BaseModel):
    username: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

# ─────────────────────────────────────────────────────────────
#  Auth Helper — Extract current user from cookie
# ─────────────────────────────────────────────────────────────
async def get_current_user(request: Request):
    """Extract and verify the JWT token from cookies. Returns user dict or None."""
    token = request.cookies.get("access_token")
    if not token:
        return None
    payload = decode_access_token(token)
    if not payload:
        return None
    user = await users_collection.find_one({"email": payload.get("sub")})
    if not user:
        return None
    return {"username": user["username"], "email": user["email"]}

# ─────────────────────────────────────────────────────────────
#  Global Model State
# ─────────────────────────────────────────────────────────────
models = {
    "classifier": None,
    "yolo": None,
    "feature_extractor": None,
    "idx_to_class": None,
    "is_image_based": True,
    "input_shape": (224, 224)
}

def load_resources():
    print("Loading resources...")
    # Load Metadata
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, 'rb') as f:
            meta = pickle.load(f)
            models["idx_to_class"] = meta['idx_to_class']
    
    # Load Classifier
    if os.path.exists(MODEL_PATH):
        models["classifier"] = load_model(MODEL_PATH)
        shape = models["classifier"].input_shape
        if isinstance(shape, list):
            shape = shape[0]
        
        models["is_image_based"] = (len(shape) == 4)
        
        if models["is_image_based"]:
            models["input_shape"] = (shape[1], shape[2])
        else:
            print("Detected Feature-based model. Loading ResNet...")
            models["input_shape"] = (224, 224)  # Default for ResNet50
            models["feature_extractor"] = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    else:
        print("WARNING: Model file not found at", MODEL_PATH)
    
    # Load YOLO
    if YOLO is not None:
        try:
            models["yolo"] = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"Could not load YOLO: {e}")

@app.on_event("startup")
async def startup_event():
    # Download models from HuggingFace if not present
    ensure_models(PROJECT_DIR)
    # Load ML models into memory
    load_resources()
    # Create unique index on email for users collection
    try:
        await users_collection.create_index("email", unique=True)
        print("  ✓ MongoDB connected successfully")
    except Exception as e:
        print(f"  ⚠ MongoDB connection issue (non-fatal): {e}")
        print("    Server will still run — auth features may be unavailable.")

# ─────────────────────────────────────────────────────────────
#  Page Routes
# ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    user = await get_current_user(request)
    return templates.TemplateResponse(request=request, name="index.html", context={"user": user})

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    user = await get_current_user(request)
    if user:
        return RedirectResponse(url="/", status_code=302)
    return templates.TemplateResponse(request=request, name="login.html")

@app.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request):
    user = await get_current_user(request)
    if user:
        return RedirectResponse(url="/", status_code=302)
    return templates.TemplateResponse(request=request, name="signup.html")

# ─────────────────────────────────────────────────────────────
#  Auth API Routes
# ─────────────────────────────────────────────────────────────

@app.post("/api/signup")
async def signup(data: SignupRequest):
    # Validate input
    if len(data.username.strip()) < 2:
        raise HTTPException(status_code=400, detail="Username must be at least 2 characters.")
    if len(data.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if "@" not in data.email:
        raise HTTPException(status_code=400, detail="Invalid email address.")

    # Check if email already exists
    existing = await users_collection.find_one({"email": data.email.lower()})
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    # Create user document
    user_doc = {
        "username": data.username.strip(),
        "email": data.email.lower().strip(),
        "hashed_password": hash_password(data.password),
        "created_at": datetime.now(timezone.utc),
    }
    await users_collection.insert_one(user_doc)

    # Create JWT token and set cookie
    token = create_access_token({"sub": user_doc["email"], "username": user_doc["username"]})
    response = JSONResponse(content={"message": "Account created successfully!", "username": user_doc["username"]})
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        max_age=60 * 60 * 24 * 7,  # 7 days
        samesite="lax",
    )
    return response

@app.post("/api/login")
async def login(data: LoginRequest):
    # Find user
    user = await users_collection.find_one({"email": data.email.lower().strip()})
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    # Verify password
    if not verify_password(data.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    # Create JWT token and set cookie
    token = create_access_token({"sub": user["email"], "username": user["username"]})
    response = JSONResponse(content={"message": "Login successful!", "username": user["username"]})
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        max_age=60 * 60 * 24 * 7,  # 7 days
        samesite="lax",
    )
    return response

@app.post("/api/logout")
async def logout():
    response = JSONResponse(content={"message": "Logged out."})
    response.delete_cookie("access_token")
    return response

@app.get("/api/me")
async def me(request: Request):
    user = await get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return user


DEFAULT_HEALTHY_TIPS = {
    "description": "Your plant appears to be in excellent health! Maintenance is key to keeping it that way.",
    "prevention": [
        "Water deeply once or twice a week rather than light daily watering.",
        "Ensure the plant receives at least 6-8 hours of sunlight.",
        "Regularly check the soil moisture before watering."
    ]
}

DEFAULT_DISEASE_TIPS = {
    "description": "A potential issue has been detected. Early intervention is the best way to save your plant.",
    "prevention": [
        "Isolate the plant if possible to prevent spread to neighbors.",
        "Remove and safely dispose of any heavily infected leaves.",
        "Ensure the plant has adequate air circulation and isn't overcrowded."
    ]
}

async def get_disease_info(class_name: str) -> dict:
    """Look up disease info from MongoDB. Falls back to defaults if not found."""
    doc = await diseases_collection.find_one(
        {"class_name": class_name},
        {"_id": 0, "description": 1, "prevention": 1, "display_name": 1, "severity": 1}
    )
    if doc:
        return doc
    # Fallback
    if "healthy" in class_name.lower():
        return DEFAULT_HEALTHY_TIPS
    return DEFAULT_DISEASE_TIPS


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    if models["classifier"] is None:
        return {"error": "Model not loaded. Please check server logs."}

    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    # Pre-process image (YOLO)
    processed_img = image
    yolo_detected = False
    crop_coords = None

    if models["yolo"] is not None:
        results = models["yolo"](image, verbose=False)
        boxes = results[0].boxes
        if len(boxes) > 0:
            max_area = 0
            best_box = None
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    best_box = [int(x1), int(y1), int(x2), int(y2)]
            if best_box:
                processed_img = image.crop((best_box[0], best_box[1], best_box[2], best_box[3]))
                yolo_detected = True
                crop_coords = best_box

    # Resize for classifier
    target_size = models["input_shape"]
    final_img = processed_img.resize(target_size)
    
    # Convert to array
    img_array = img_to_array(final_img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Predict
    if models["is_image_based"]:
        predictions = models["classifier"].predict(img_array, verbose=0)
    else:
        features = models["feature_extractor"].predict(img_array, verbose=0)
        predictions = models["classifier"].predict(features, verbose=0)
    
    # Results
    predicted_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_idx])
    predicted_class = models["idx_to_class"][predicted_idx]
    
    # Get Disease Info from MongoDB
    info = await get_disease_info(predicted_class)
            
    # Top 3
    top_3_indices = np.argsort(predictions[0])[::-1][:3]
    top_3 = []
    for idx in top_3_indices:
        name = models["idx_to_class"][idx].replace('___', ' - ').replace('_', ' ')
        conf = float(predictions[0][idx])
        top_3.append({"name": name, "confidence": conf})

    result = {
        "class": predicted_class.replace('___', ' - ').replace('_', ' '),
        "confidence": confidence,
        "yolo_detected": yolo_detected,
        "description": info["description"],
        "prevention": info["prevention"],
        "severity": info.get("severity", "unknown"),
        "display_name": info.get("display_name", ""),
        "top_3": top_3
    }

    # Save prediction to history if user is logged in
    user = await get_current_user(request)
    if user:
        history_doc = {
            "email": user["email"],
            "predicted_class": result["class"],
            "confidence": confidence,
            "created_at": datetime.now(timezone.utc),
        }
        await predictions_collection.insert_one(history_doc)

    return result

# ─────────────────────────────────────────────────────────────
#  Prediction History Route & Stats
# ─────────────────────────────────────────────────────────────
@app.get("/api/history")
async def get_history(request: Request):
    user = await get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    
    cursor = predictions_collection.find(
        {"email": user["email"]},
        {"_id": 0, "predicted_class": 1, "confidence": 1, "created_at": 1}
    ).sort("created_at", -1).limit(20)
    
    history = await cursor.to_list(length=20)
    # Convert datetime to string for JSON serialization
    for item in history:
        item["created_at"] = item["created_at"].isoformat()
    return {"history": history}

@app.get("/api/history/stats")
async def get_history_stats(request: Request):
    user = await get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    
    # Get all predictions for this user
    cursor = predictions_collection.find(
        {"email": user["email"]},
        {"_id": 0, "predicted_class": 1, "confidence": 1, "created_at": 1}
    )
    predictions = await cursor.to_list(length=None)
    
    # Retrieve all diseases to build plant and severity lookup
    disease_docs = await diseases_collection.find({}, {"class_name": 1, "severity": 1, "plant": 1}).to_list(length=100)
    severity_map = {}
    for d in disease_docs:
        clean_name = d["class_name"].replace('___', ' - ').replace('_', ' ')
        severity_map[clean_name] = {
            "severity": d.get("severity", "unknown"),
            "plant": d.get("plant", "Unknown")
        }
        
    disease_counts = {}
    plant_counts = {}
    health_counts = {"Healthy": 0, "Diseased": 0}
    severity_counts = {"none": 0, "moderate": 0, "high": 0, "critical": 0, "unknown": 0}
    
    for p in predictions:
        pred_class = p["predicted_class"]
        
        # 1. Disease counts
        disease_counts[pred_class] = disease_counts.get(pred_class, 0) + 1
        
        # 2. Plant & Severity Lookup
        details = severity_map.get(pred_class)
        if details:
            plant = details["plant"]
            severity = details["severity"]
        else:
            # Parse from name if not matching directly
            parts = pred_class.split(" - ")
            plant = parts[0] if len(parts) > 0 else "Unknown"
            severity = "none" if "healthy" in pred_class.lower() else "unknown"
            
        plant_counts[plant] = plant_counts.get(plant, 0) + 1
        
        # 3. Healthy vs Diseased
        if "healthy" in pred_class.lower():
            health_counts["Healthy"] += 1
        else:
            health_counts["Diseased"] += 1
            
        # 4. Severity counts
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
    return {
        "total_scans": len(predictions),
        "disease_counts": disease_counts,
        "plant_counts": plant_counts,
        "health_counts": health_counts,
        "severity_counts": severity_counts
    }

@app.get("/api/diseases")
async def get_all_diseases():
    cursor = diseases_collection.find({}, {"_id": 0})
    diseases = await cursor.to_list(length=100)
    return {"diseases": diseases}

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="localhost", port=port)
