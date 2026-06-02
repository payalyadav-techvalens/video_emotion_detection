import os
import cv2
import numpy as np
import keras


MODEL_PATH = "models/emotion_model.keras"

IMG_SIZE = 48

CLASS_LABELS = {
    0: "angry",
    1: "fear",
    2: "happy",
    3: "sad"
}


model = None


def load_emotion_model():
    """
    Load trained custom emotion model only once.
    """
    global model

    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

        model = keras.models.load_model(MODEL_PATH, compile=False)

    return model


def preprocess_face_image(face_path):
    """
    Preprocess cropped face image before prediction.

    Steps:
    1. Read image
    2. Convert to grayscale
    3. Resize to 48x48
    4. Normalize pixel values
    5. Add batch and channel dimensions
    """

    image = cv2.imread(face_path)

    if image is None:
        raise ValueError(f"Unable to read image: {face_path}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized_image = cv2.resize(gray_image, (IMG_SIZE, IMG_SIZE))

    normalized_image = resized_image / 255.0

    input_image = np.expand_dims(normalized_image, axis=-1)
    input_image = np.expand_dims(input_image, axis=0)

    return input_image


def predict_emotions_with_custom_model(face_paths):
    """
    Predict emotions for cropped face images using our trained CNN model.
    """

    emotion_model = load_emotion_model()

    emotion_results = []

    for face_path in face_paths:
        try:
            input_image = preprocess_face_image(face_path)

            predictions = emotion_model.predict(input_image, verbose=0)

            predicted_index = int(np.argmax(predictions[0]))
            confidence = float(np.max(predictions[0]))

            predicted_emotion = CLASS_LABELS[predicted_index]

            emotion_scores = {
                CLASS_LABELS[i]: float(score)
                for i, score in enumerate(predictions[0])
            }

            emotion_results.append({
                "face_path": face_path,
                "dominant_emotion": predicted_emotion,
                "confidence": round(confidence * 100, 2),
                "emotion_scores": emotion_scores
            })

        except Exception as e:
            emotion_results.append({
                "face_path": face_path,
                "dominant_emotion": "error",
                "confidence": 0,
                "emotion_scores": {},
                "error": str(e)
            })

    return emotion_results