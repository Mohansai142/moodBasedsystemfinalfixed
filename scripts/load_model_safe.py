from tensorflow.keras.models import load_model

model = load_model(
    "models/emotion_model.keras",
    compile=False
)

print("✅ Emotion model loaded safely")
