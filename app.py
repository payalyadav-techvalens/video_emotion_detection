import streamlit as st
import os
import uuid

from src.video_processor import extract_frames
from src.face_detector import detect_faces_from_frames
from src.emotion_predictor import predict_emotions_from_faces
from src.result_aggregator import aggregate_emotion_results
from src.custom_emotion_predictor import predict_emotions_with_custom_model


UPLOAD_DIR = "uploads"


def save_uploaded_video(uploaded_file):
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_extension = uploaded_file.name.split(".")[-1]
    unique_file_name = f"{uuid.uuid4()}.{file_extension}"
    video_path = os.path.join(UPLOAD_DIR, unique_file_name)

    with open(video_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    return video_path


st.set_page_config(
    page_title="Video Emotion Analyzer",
    page_icon="🎭",
    layout="centered"
)

st.title("Video Emotion Analyzer")
st.write("Upload a video and the system will detect emotions from the face in that video.")

uploaded_video = st.file_uploader(
    "Upload your video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_video is not None:
    st.success("Video uploaded successfully.")

    st.video(uploaded_video)

    video_path = save_uploaded_video(uploaded_video)

    st.info(f"Video saved at: {video_path}")

    if st.button("Extract Frames"):
        with st.spinner("Extracting frames from video..."):
            frame_paths = extract_frames(video_path)

        st.success(f"Extracted {len(frame_paths)} frames successfully.")

        if frame_paths:
            st.image(frame_paths[:5],
                caption=[f"Frame {i+1}" for i in range(len(frame_paths[:5]))]
            )
        
        with st.spinner("Detecting faces from extracted frames..."):
            face_paths = detect_faces_from_frames(frame_paths)

        st.success(f"Detected and saved {len(face_paths)} face images.")

        if face_paths:
            st.image(
                face_paths[:5],
                caption=[f"Face {i+1}" for i in range(len(face_paths[:5]))]
            )

            with st.spinner("Predicting emotions from detected faces..."):
                emotion_results = predict_emotions_with_custom_model(face_paths)

            st.success("Emotion prediction completed.")

            for result in emotion_results[:5]:
                st.write(
                    f"Face: `{result['face_path']}` → Emotion: **{result['dominant_emotion']}** "
                    f"Confidence: **{result.get('confidence', 0)}%**"
                )
            
            emotion_summary = aggregate_emotion_results(emotion_results)

            st.subheader("Final Video Emotion Summary")

            st.write(f"Total faces analyzed: **{emotion_summary['total_faces']}**")
            st.write(f"Final Emotion: **{emotion_summary['final_emotion'].upper()}**")

            if len(emotion_summary.get("top_emotions", [])) > 1:
                st.info(
                    f"Tie detected between: {', '.join(emotion_summary['top_emotions'])}. "
                    f"Selected final emotion using priority rule."
                )

            st.write("Emotion Percentage:")

            for emotion, percentage in emotion_summary["emotion_percentages"].items():
                st.write(f"{emotion.capitalize()}: **{percentage}%**")
        
        else:
            st.warning("No faces detected in the extracted frames.")