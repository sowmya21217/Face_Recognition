# face_emotion_api.py

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import face_recognition
from deepface import DeepFace
import numpy as np
import os
import shutil
import uuid
import logging

# --- Configuration ---
UPLOAD_DIR = "uploaded_images"
KNOWN_FACES_DIR = 'known_popular_faces'

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Face & Emotion Recognition API",
    description="API for detecting faces, recognizing popular individuals, and analyzing emotions.",
    version="1.0.0"
)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins for development. In production, specify your frontend URL(s)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global variables to store known face encodings and names ---
known_face_encodings = []
known_face_names = []

# --- Load Known Faces and Encode Their "Special Features" on API Startup ---
@app.on_event("startup")
async def load_known_faces_on_startup():
    global known_face_encodings, known_face_names

    logger.info(f"API Startup: Loading known faces from directory: {KNOWN_FACES_DIR}")
    
    # Check if the directory exists and is not empty
    if not os.path.exists(KNOWN_FACES_DIR) or not os.listdir(KNOWN_FACES_DIR):
        logger.warning(f"Known faces directory '{KNOWN_FACES_DIR}' is empty or does not exist.")
        logger.warning("Face recognition will not be performed until known faces are added.")
        return

    for person_name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
        if os.path.isdir(person_dir):
            logger.info(f"  Processing images for: {person_name}")
            for image_name in os.listdir(person_dir):
                image_path = os.path.join(person_dir, image_name)
                if image_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    try:
                        image = face_recognition.load_image_file(image_path)
                        face_encodings = face_recognition.face_encodings(image)

                        if face_encodings:
                            known_face_encodings.append(face_encodings[0])
                            known_face_names.append(person_name)
                        else:
                            logger.warning(f"    - No face found in {image_name}. Skipping.")
                    except Exception as e:
                        logger.error(f"    - ERROR processing {image_name}: {e}")
                else:
                    pass # Skip non-image files

    if not known_face_encodings:
        logger.warning(f"No known faces found or encoded in '{KNOWN_FACES_DIR}'. Recognition will not work.")
    else:
        logger.info(f"API Startup: Successfully encoded {len(known_face_encodings)} known faces.")


# --- API Endpoint for Image Analysis ---
@app.post("/analyze-image/")
async def analyze_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"Uploaded file saved to: {file_path}")

        image_rgb = face_recognition.load_image_file(file_path)
        image_bgr = cv2.imread(file_path)

        if image_rgb is None or image_bgr is None or image_rgb.size == 0 or image_bgr.size == 0:
            raise HTTPException(status_code=400, detail="Could not load image file after upload.")

        face_locations = face_recognition.face_locations(image_rgb)
        test_face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
        logger.info(f"Detected {len(face_locations)} face(s) using face_recognition.")

        deepface_results = []
        if len(face_locations) > 0:
            try:
                logger.info("Starting DeepFace emotion analysis...")
                deepface_results = DeepFace.analyze(
                    img_path=image_bgr,
                    actions=['emotion'],
                    enforce_detection=False
                )
                logger.info(f"DeepFace analysis complete. Found {len(deepface_results)} DeepFace results.")
            except ValueError as ve:
                logger.warning(f"DeepFace could not detect any faces for emotion analysis: {ve}")
                deepface_results = []
            except Exception as e:
                logger.error(f"Error during DeepFace analysis: {e}")
                deepface_results = []
        else:
            logger.info("No faces detected by face_recognition, skipping DeepFace analysis.")

        analysis_results = []
        for i, face_encoding in enumerate(test_face_encodings):
            top, right, bottom, left = face_locations[i]
            
            name = "Unknown"
            if known_face_encodings:
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                if True in matches:
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
            
            emotion = "N/A"
            if deepface_results:
                fr_center_x = (left + right) // 2
                fr_center_y = (top + bottom) // 2
                
                min_dist = float('inf')
                best_emotion_result = None
                
                for df_res in deepface_results:
                    df_region = df_res['region']
                    df_x, df_y, df_w, df_h = df_region['x'], df_region['y'], df_region['w'], df_region['h']
                    df_center_x = df_x + df_w // 2
                    df_center_y = df_y + df_h // 2
                    
                    dist = np.sqrt((fr_center_x - df_center_x)**2 + (fr_center_y - df_center_y)**2)
                    
                    # MODIFIED: Increased distance threshold for matching DeepFace results
                    if dist < min_dist and dist < 200: # Increased from 100 to 200 for more tolerance
                        min_dist = dist
                        best_emotion_result = df_res
                
                if best_emotion_result and 'emotions' in best_emotion_result:
                    dominant_emotion = max(best_emotion_result['emotions'], key=best_emotion_result['emotions'].get)
                    emotion_score = best_emotion_result['emotions'][dominant_emotion]
                    emotion = f"{dominant_emotion} ({emotion_score:.1f}%)"
            
            analysis_results.append({
                "name": name,
                "emotion": emotion,
                "location": [top, right, bottom, left]
            })

        logger.info(f"Analysis complete for {file.filename}. Found {len(analysis_results)} faces.")
        return JSONResponse(content={"faces": analysis_results})

    except Exception as e:
        logger.exception(f"Unhandled error during analysis for {file.filename}")
        raise HTTPException(status_code=500, detail=f"Internal server error during analysis: {e}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temporary file: {file_path}")

