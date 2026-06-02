import cv2
import os
import shutil


def clear_output_folder(output_dir):
    """
    Clear old extracted frames before saving new frames.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(output_dir, exist_ok=True)


def extract_frames(video_path, output_dir="outputs/frames", frame_interval=10):
    """
    Extract frames from uploaded video.
    """

    clear_output_folder(output_dir)

    video_capture = cv2.VideoCapture(video_path)

    if not video_capture.isOpened():
        raise ValueError("Unable to open video file.")

    frame_paths = []
    frame_count = 0
    saved_count = 0

    while True:
        success, frame = video_capture.read()

        if not success:
            break

        if frame_count % frame_interval == 0:
            frame_name = f"frame_{saved_count}.jpg"
            frame_path = os.path.join(output_dir, frame_name)

            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)

            saved_count += 1

        frame_count += 1

    video_capture.release()

    return frame_paths