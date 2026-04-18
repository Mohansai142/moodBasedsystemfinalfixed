def build_bert_input(detected_emotion, user_text=None):
    """
    Combines facial emotion and user text into a single sentence for BERT.
    Uses emotion-specific default phrases so BERT intent stays accurate
    even when the user hasn't typed anything.
    """

    # Emotion-specific default phrases that match BERT's intent templates
    emotion_defaults = {
        "Happy":    "I want happy and uplifting music",
        "Sad":      "I want comforting and emotional songs to cope with sadness",
        "Angry":    "I want calm and relaxing music to cool down",
        "Fear":     "I want calm and peaceful music to feel safe",
        "Surprise": "I want energetic and fun music",
        "Disgust":  "I want calm and soothing music",
        "Neutral":  "I want calm and relaxing background music",
    }

    if user_text and user_text.strip() != "":
        return f"Detected emotion: {detected_emotion}. User wants: {user_text}"
    else:
        default_phrase = emotion_defaults.get(detected_emotion, "I want calm music")
        return f"Detected emotion: {detected_emotion}. {default_phrase}"

if __name__ == "__main__":
    print(build_bert_input("Sad", "I want calm peaceful music"))
    print(build_bert_input("Happy", "I want energetic songs"))
    print(build_bert_input("Sad"))
    print(build_bert_input("Angry"))
    print(build_bert_input("Neutral"))
