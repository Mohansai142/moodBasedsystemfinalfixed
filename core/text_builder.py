def build_bert_input(detected_emotion, user_text=None):
    """
    Combines facial emotion and user text into a single sentence for BERT.
    """
    if user_text and user_text.strip() != "":
        return f"Detected emotion: {detected_emotion}. User wants: {user_text}"
    
    # Emotion-specific defaults to ensure BERT picks the correct music intent
    defaults = {
        "Happy": "User wants positive and uplifting music.",
        "Sad": "User wants comforting emotional music.",
        "Angry": "User wants calm and relaxing music.",
        "Fear": "User wants calm and relaxing music.",
        "Disgust": "User wants calm and relaxing music.",
        "Surprise": "User wants energetic and loud music.",
        "Neutral": "User wants music to focus and study."
    }
    
    fallback = defaults.get(detected_emotion, "User wants positive music.")
    return f"Detected emotion: {detected_emotion}. {fallback}"

if __name__ == "__main__":
    print(build_bert_input("Sad", "I want calm peaceful music"))
    print(build_bert_input("Happy"))
    print(build_bert_input("Angry"))
