from deepface import DeepFace


def predict_emotions_from_faces(face_paths):
    """
    Predict emotion for each cropped face image.

    Args:
        face_paths: List of cropped face image paths.

    Returns:
        List of emotion prediction results.
    """

    emotion_results = []

    for face_path in face_paths:
        try:
            result = DeepFace.analyze(
                img_path=face_path,
                actions=["emotion"],
                enforce_detection=False
            )

            if isinstance(result, list):
                result = result[0]

            dominant_emotion = result.get("dominant_emotion")
            emotion_scores = result.get("emotion")

            emotion_results.append({
                "face_path": face_path,
                "dominant_emotion": dominant_emotion,
                "emotion_scores": emotion_scores
            })

        except Exception as e:
            emotion_results.append({
                "face_path": face_path,
                "dominant_emotion": "error",
                "emotion_scores": {},
                "error": str(e)
            })

    return emotion_results