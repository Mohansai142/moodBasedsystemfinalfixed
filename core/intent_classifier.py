# -----------------------------
# Simple Keyword-Based Intent Classification
# -----------------------------

def predict_intent(text):
    """
    Simple keyword-based intent prediction
    Returns: (intent, confidence)
    """
    text_lower = text.lower()
    
    # Define keyword patterns for each intent
    intent_keywords = {
        "calm": ["calm", "relax", "peaceful", "soothing", "quiet", "meditation", "sleep"],
        "energetic": ["energetic", "loud", "workout", "gym", "party", "dance", "upbeat"],
        "uplifting": ["happy", "positive", "motivating", "cheerful", "joy", "uplifting"],
        "focus": ["focus", "study", "concentration", "work", "instrumental", "background"],
        "sad_comfort": ["sad", "emotional", "comforting", "melancholy", "heartbreak", "cry"]
    }
    
    # Count keyword matches for each intent
    intent_scores = {}
    for intent, keywords in intent_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        intent_scores[intent] = score
    
    # Find best intent
    best_intent = max(intent_scores, key=intent_scores.get)
    best_score = intent_scores[best_intent]
    
    # If no keywords matched, default to "focus"
    if best_score == 0:
        best_intent = "focus"
        best_score = 0.5
    
    # Normalize confidence (0.5 to 1.0)
    confidence = min(0.5 + (best_score * 0.1), 1.0)
    
    return best_intent, confidence


# -----------------------------
# Test block
# -----------------------------
if __name__ == "__main__":
    test_texts = [
        "I feel sad and want calm music",
        "I want loud music for workout",
        "I need music to study",
        "I feel low and want emotional songs",
        "I want happy and motivating songs"
    ]

    for text in test_texts:
        intent, score = predict_intent(text)
        print(f"Text: {text}")
        print(f"Predicted intent: {intent}, score: {score:.2f}")
        print("-" * 40)
