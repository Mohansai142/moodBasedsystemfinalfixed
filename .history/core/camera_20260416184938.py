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
SMOOTHING_FRAMES = 5    # Smooth across multiple frames to stop fast shifting
DEBUG_MODE       = True  # Enable debug spam to debug silent failure

# =========================================================
# EMOTION DETECTOR MODEL
# =========================================================
MODEL_PATH = "models/emotion_model.keras"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    print("[OK] Legacy emotion model loaded", flush=True)
except Exception as e:
    raise RuntimeError(f"Failed to load model: {str(e)}")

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
    0: "Surprise",
    1: "Fear",
    2: "Disgust",
    3: "Happy",
    4: "Sad",
    5: "Angry",
    6: "Neutral"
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

        # ── Legacy keras model fallback ──────────────────────────────────
        import tensorflow as tf
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            
            # Histogram equalization to flatten lighting and remove shadows
            face = cv2.equalizeHist(face)
            
            face = face.astype("float32") / 255.0
            face = np.expand_dims(face, axis=(0, -1))

            preds  = model.predict(face, verbose=0)[0]
            
            # Only apply softmax if not already probabilities
            if np.max(preds) > 1.0 or np.min(preds) < 0.0:
                preds = np.exp(preds - np.max(preds))
                preds = preds / np.sum(preds)
                
            # Class bias correction: Keras FER models usually struggle heavily with Anger/Fear/Sad
            # We artificially boost their probabilities so they are easier for the model to predict class 5 (Anger)
            preds[5] *= 1.6  # Boost Angry by 60%
            preds[1] *= 1.4  # Boost Fear
            preds[2] *= 1.4  # Boost Disgust
            preds[4] *= 1.4  # Boost Sad
            
            # Re-normalize to 1.0
            preds = preds / np.sum(preds)
                
            idx    = int(np.argmax(preds))
            conf   = float(preds[idx])
            label  = emotion_dict[idx]

            emotion_smoother.add_prediction(label, conf)
            label, confidence = emotion_smoother.get_smoothed_prediction()

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame, f"{label} ({confidence:.2f})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
            )
            break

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
