import cv2
import os
import shutil


def clear_output_folder(output_dir):
    """
    Clear old face images before saving new detected faces.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(output_dir, exist_ok=True)


def detect_faces_from_frames(frame_paths, output_dir="outputs/faces"):
    """
    Detect faces from extracted frames and save only valid cropped face images.

    Improvements:
    1. Clears old faces before new detection.
    2. Uses stricter Haar Cascade parameters.
    3. Ignores very small detections.
    4. Validates face using eye detection.
    """

    clear_output_folder(output_dir)

    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"

    face_detector = cv2.CascadeClassifier(face_cascade_path)
    eye_detector = cv2.CascadeClassifier(eye_cascade_path)

    face_paths = []
    face_count = 0

    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)

        if frame is None:
            continue

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.2,
            minNeighbors=8,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Ignore very small or abnormal detections
            if w < 80 or h < 80:
                continue

            face_gray = gray_frame[y:y+h, x:x+w]
            face_color = frame[y:y+h, x:x+w]

            eyes = eye_detector.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(15, 15)
            )

            # Real face usually has at least one/two eye-like regions.
            # This helps remove background false detections.
            if len(eyes) < 1:
                continue

            face_name = f"face_{face_count}.jpg"
            face_path = os.path.join(output_dir, face_name)

            cv2.imwrite(face_path, face_color)
            face_paths.append(face_path)

            face_count += 1

    return face_paths