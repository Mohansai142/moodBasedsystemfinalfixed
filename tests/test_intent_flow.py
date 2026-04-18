from core.text_builder import build_bert_input
from core.intent_classifier import predict_intent

# Simulated inputs (for now)
detected_emotion = "sad"
user_text = "I want calm and peaceful music"

# Build BERT input text
bert_input = build_bert_input(detected_emotion, user_text)

print("BERT INPUT TEXT:")
print(bert_input)
print("-" * 50)

# Predict intent
intent, confidence = predict_intent(bert_input)

print(f"Predicted Intent: {intent}")
print(f"Confidence Score: {confidence:.2f}")
