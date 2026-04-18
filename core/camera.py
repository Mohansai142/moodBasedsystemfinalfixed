import cv2
import numpy as np
import pandas as pd
import os
from threading import Thread

# ===================== NEW IMPORTS (STEP 10) =====================
from core.text_builder import build_bert_input
from core.intent_classifier import predict_intent
import sys

# Global variables to share with app.py
last_emotion_text = "Neutral"
last_intent = "calm"

def update_global_emotion(emotion, intent):
    """Update global emotion and intent for app.py"""
    global last_emotion_text, last_intent
    last_emotion_text = emotion
    last_intent = intent

# ================================================================

# =========================================================
# CONFIG
# =========================================================
MAX_HISTORY      = 10   # Shorter history → emotion switches faster
MIN_CONFIDENCE   = 0.20 # Ignore predictions that are too uncertain
SMOOTHING_FRAMES = 10    # Increased to smooth across 10 frames to stop annoying flickering
DEBUG_MODE       = True  # Enable debug spam to debug silent failure

# =========================================================
# EMOTION DETECTOR MODEL
# =========================================================
# =========================================================
# PRIORITY: Try DeepFace first, then fallback model
# =========================================================

# Try to import and initialize DeepFace as primary choice
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    print("=" * 50)
    print("🎯 DEEPFACE MODEL LOADED - PRIMARY EMOTION DETECTOR")
    print("=" * 50)
    print("[OK] DeepFace loaded", flush=True)
except Exception as e:
    print(f"[WARN] DeepFace import failed: {e}")
    DEEPFACE_AVAILABLE = False
    
    # Load fallback model as primary if DeepFace not available
    MODEL_PATH = "models/emotion_model.keras"
    model = None
    if os.path.exists(MODEL_PATH):
        try:
                import tensorflow as tf
                from tensorflow.keras.models import load_model
                model = load_model(MODEL_PATH)
                print("[OK] Old model loaded", flush=True)
        except Exception as e:
                print(f"[WARN] Failed to load old model: {str(e)}")
                model = None
    else:
        print("[WARN] Old model file not found")

# Load old model as backup if DeepFace is available
if DEEPFACE_AVAILABLE:
    MODEL_PATH = "models/emotion_model.keras"
    model = None
    if os.path.exists(MODEL_PATH):
        try:
                import tensorflow as tf
                from tensorflow.keras.models import load_model
                model = load_model(MODEL_PATH)
                print("[OK] Old model loaded as backup", flush=True)
        except Exception as e:
                print(f"[WARN] Failed to load backup model: {str(e)}")
                model = None
    else:
        print("[WARN] Old model file not found - DeepFace only mode")

# =========================================================
# FACE DETECTOR  (for bounding box display)
# =========================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================================================
# EMOTION LABEL MAPPING
# =========================================================
# FER returns lowercase: angry, disgust, fear, happy, sad, surprise, neutral
# Legacy RAF-DB model index → label
emotion_dict = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise"
}



# =========================================================
# GLOBAL STATE
# =========================================================
from collections import deque

emotion_history = []
last_frame = np.zeros((500, 600, 3), dtype=np.uint8)

# ================= PREDICTION SMOOTHING =================
class EmotionSmoother:
    """Smooth predictions over multiple frames"""
    def __init__(self, window_size=SMOOTHING_FRAMES):
        self.window      = deque(maxlen=window_size)
        self.window_size = window_size

    def add_prediction(self, emotion_label, confidence):
        self.window.append((emotion_label, confidence))

    def get_smoothed_prediction(self):
        if not self.window:
            return "Neutral", 0.0
        weighted = {}
        for label, conf in self.window:
            weighted[label] = weighted.get(label, 0) + conf
        best = max(weighted, key=weighted.get)
        best_conf = weighted[best] / len(self.window)
        return best, best_conf

emotion_smoother = EmotionSmoother()

# =========================================================
# HELPERS
# =========================================================
def get_final_emotion_index():
    if not emotion_history:
        return 6  # Neutral
    values, counts = np.unique(emotion_history, return_counts=True)
    return int(values[np.argmax(counts)])

# =========================================================
# CAMERA THREAD
# =========================================================
class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.stream.isOpened():
            self.stream = cv2.VideoCapture(src)
        self.grabbed, self.frame = self.stream.read()
        self.stopped = False

    def start(self):
        Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            self.grabbed, self.frame = self.stream.read()
        self.stream.release()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True

# =========================================================
# VIDEO CAMERA
# =========================================================
class VideoCamera:
    def __init__(self):
        self.vs = WebcamVideoStream(src=0).start()

    def stop(self):
        self.vs.stop()

    def get_frame(self):
        global last_frame, emotion_history

        frame = self.vs.read()
        if frame is None:
            _, jpeg = cv2.imencode(".jpg", last_frame)
            return jpeg.tobytes(), None

        frame = cv2.resize(frame, (600, 500))

        label      = None
        confidence = 0.0

        # ── PRIORITY: DeepFace First, Fallback Second ──────────────────────────────────
        if DEEPFACE_AVAILABLE:
            try:
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    # Extract larger face region for DeepFace (add 30% padding)
                    pad_w = int(w * 0.30)
                    pad_h = int(h * 0.30)
                    
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    x2 = min(frame.shape[1], x + w + pad_w)
                    y2 = min(frame.shape[0], y + h + pad_h)
                    
                    face_region = frame[y1:y2, x1:x2]
                    
                    print(f"[DEBUG] Face region: ({x1},{y1}) to ({x2},{y2}) size: {x2-x1}x{y2-y1}")
                    
                    # Try DeepFace emotion detection
                    result = DeepFace.analyze(
                        face_region,
                        actions=['emotion'],
                        enforce_detection=False,
                        detector_backend='opencv'
                    )
                    
                    print(f"[DEBUG] DeepFace result: {result}")
                    
                    if result and len(result) > 0:
                        emotion = result[0]['dominant_emotion']
                        confidence = result[0]['emotion'][emotion] / 100
                        
                        print(f"[DEBUG] DeepFace detected: {emotion} with {confidence:.2f} confidence")
                        
                        # Map DeepFace emotions to our 7 emotions
                        emotion_lower = emotion.lower()
                        if emotion_lower in ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']:
                            label = emotion.capitalize()
                            confidence = float(confidence)
                            print(f"[DeepFace] {label} ({confidence:.2f})")
                            break
                        else:
                            print(f"[DEBUG] Emotion '{emotion}' not in our list")
                    else:
                        print(f"[DEBUG] DeepFace returned empty result")
                            
            except Exception as deepface_error:
                print(f"[DeepFace failed: {deepface_error}] - Using fallback model")
                
                # ── Fallback to legacy keras model (only if available) ──────────────────────────────────
                if model is not None:
                    import tensorflow as tf
                    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                    for (x, y, w, h) in faces:
                        # Solution 2: Add 20% padding to the bounding box to capture eyebrows and chin!
                        pad_w = int(w * 0.20)
                        pad_h = int(h * 0.20)
                        
                        x1 = max(0, x - pad_w)
                        y1 = max(0, y - pad_h)
                        x2 = min(frame.shape[1], x + w + pad_w)
                        y2 = min(frame.shape[0], y + h + pad_h)
                        
                        face = gray[y1:y2, x1:x2]
                        face = cv2.resize(face, (48, 48))
                        
                        # (Removed equalizeHist because it darkens shadows massively, triggering false 'Anger')
                        
                        face = face.astype("float32") / 255.0
                        face = np.expand_dims(face, axis=(0, -1))

                        # Using model() instead of model.predict() because it is roughly 3x faster for single webcam frames
                        preds  = model(face, training=False).numpy()[0]
                    
                    # Only apply softmax if not already probabilities
                        if np.max(preds) > 1.0 or np.min(preds) < 0.0:
                            preds = np.exp(preds - np.max(preds))
                            preds = preds / np.sum(preds)
                            
                        # Removed all bias corrections to let the raw Neural Network probabilities speak for themselves
                        # Re-normalize to 1.0 just in case
                        preds = preds / np.sum(preds)
                            
                        idx    = int(np.argmax(preds))
                        conf   = float(preds[idx])
                        label  = emotion_dict[idx]
                        
                        # --- Anti-Bias Thresholds (Fixing the Neutral -> Angry bug) ---
                        # If the AI guesses Angry but isn't VERY confident, it is usually just a shadow on a Neutral face.
                        # We force it to require 60% confidence before it is allowed to say 'Angry'
                        if label == "Angry" and conf < 0.60:
                            label = "Neutral"
                            conf  = float(preds[4])  # Index 4 is Neutral
                        
                        # Same for Sadness (often confused with Neutral)
                        if label == "Sad" and conf < 0.50:
                            label = "Neutral"
                            conf  = float(preds[4])
                        
                        print(f"[Fallback Model] {label} ({conf:.2f})")
                        break
        else:
            # ── DeepFace not available, use fallback model only ──────────────────────────────────
            if model is not None:
                import tensorflow as tf
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    # Solution 2: Add 20% padding to the bounding box to capture eyebrows and chin!
                    pad_w = int(w * 0.20)
                    pad_h = int(h * 0.20)
                    
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    x2 = min(frame.shape[1], x + w + pad_w)
                    y2 = min(frame.shape[0], y + h + pad_h)
                    
                    face = gray[y1:y2, x1:x2]
                    face = cv2.resize(face, (48, 48))
                    
                    # (Removed equalizeHist because it darkens shadows massively, triggering false 'Anger')
                    
                    face = face.astype("float32") / 255.0
                    face = np.expand_dims(face, axis=(0, -1))

                    # Using model() instead of model.predict() because it is roughly 3x faster for single webcam frames
                    preds  = model(face, training=False).numpy()[0]
                
                # Only apply softmax if not already probabilities
                    if np.max(preds) > 1.0 or np.min(preds) < 0.0:
                        preds = np.exp(preds - np.max(preds))
                        preds = preds / np.sum(preds)
                        
                    # Removed all bias corrections to let the raw Neural Network probabilities speak for themselves
                    # Re-normalize to 1.0 just in case
                    preds = preds / np.sum(preds)
                        
                    idx    = int(np.argmax(preds))
                    conf   = float(preds[idx])
                    label  = emotion_dict[idx]
                    
                    # --- Anti-Bias Thresholds (Fixing the Neutral -> Angry bug) ---
                    # If the AI guesses Angry but isn't VERY confident, it is usually just a shadow on a Neutral face.
                    # We force it to require 60% confidence before it is allowed to say 'Angry'
                    if label == "Angry" and conf < 0.60:
                        label = "Neutral"
                        conf  = float(preds[4])  # Index 4 is Neutral
                    
                    # Same for Sadness (often confused with Neutral)
                    if label == "Sad" and conf < 0.50:
                        label = "Neutral"
                        conf  = float(preds[4])
                    
                    print(f"[Fallback Model] {label} ({conf:.2f})")
                    break

        # Process detected emotion (common for both DeepFace and fallback)
        if label:
            emotion_smoother.add_prediction(label, confidence if confidence > 0 else 0.5)
            label, confidence = emotion_smoother.get_smoothed_prediction()

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame, f"{label} ({confidence:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
            )

        # ── Update history + BERT ────────────────────────────────────────
        if label:
            # Map label back to index for history (use closest match)
            rev = {v: k for k, v in emotion_dict.items()}
            history_idx = rev.get(label, 6)
            emotion_history.append(history_idx)
            emotion_history[:] = emotion_history[-MAX_HISTORY:]

            bert_text = build_bert_input(label)
            intent, bert_conf = predict_intent(bert_text)
            update_global_emotion(label, intent)

            print("-" * 40, flush=True)
            print("Detected emotion:", label, flush=True)
            print(f"Confidence:       {confidence:.3f}", flush=True)
            print("Predicted intent:", intent, bert_conf, flush=True)
            print("-" * 40, flush=True)

        last_frame = frame.copy()
        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes(), None
