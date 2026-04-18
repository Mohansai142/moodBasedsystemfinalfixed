def build_bert_input(detected_emotion, user_text=None):
    """
    Combines facial emotion and user text into a single sentence for BERT.
    """

    if user_text and user_text.strip() != "":
        return f"Detected emotion: {detected_emotion}. User wants: {user_text}"
    else:
        return f"Detected emotion: {detected_emotion}. User wants comforting music."
if __name__ == "__main__":
    print(build_bert_input("sad", "I want calm peaceful music"))
    print(build_bert_input("happy", "I want energetic songs"))
    print(build_bert_input("sad"))
