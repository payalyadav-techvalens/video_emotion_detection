from collections import Counter


def aggregate_emotion_results(emotion_results):
    """
    Aggregate emotion predictions and calculate percentage summary.

    Tie handling:
    If multiple emotions have same highest count, prefer stronger visible emotions
    over neutral.
    """

    valid_emotions = []

    for result in emotion_results:
        emotion = result.get("dominant_emotion")

        if emotion and emotion != "error":
            valid_emotions.append(emotion)

    if not valid_emotions:
        return {
            "total_faces": 0,
            "emotion_counts": {},
            "emotion_percentages": {},
            "final_emotion": "No emotion detected"
        }

    emotion_counts = Counter(valid_emotions)
    total_faces = len(valid_emotions)

    emotion_percentages = {}

    for emotion, count in emotion_counts.items():
        percentage = round((count / total_faces) * 100, 2)
        emotion_percentages[emotion] = percentage

    max_count = max(emotion_counts.values())

    top_emotions = [
        emotion for emotion, count in emotion_counts.items()
        if count == max_count
    ]

    emotion_priority = [
        "happy",
        "sad",
        "angry",
        "fear",
        "surprise",
        "disgust",
        "neutral"
    ]

    final_emotion = top_emotions[0]

    for emotion in emotion_priority:
        if emotion in top_emotions:
            final_emotion = emotion
            break

    return {
        "total_faces": total_faces,
        "emotion_counts": dict(emotion_counts),
        "emotion_percentages": emotion_percentages,
        "final_emotion": final_emotion,
        "top_emotions": top_emotions
    }