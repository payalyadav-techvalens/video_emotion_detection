So our first version architecture can be:

Frontend / UI
    ↓
Upload video file
    ↓
Backend API
    ↓
Video Processing Module
    ↓
Face Detection Module
    ↓
Emotion Prediction Model
    ↓
Result Aggregation Module
    ↓
Response to UI


For implementation, we can keep it simple first:

Streamlit UI
    ↓
Upload video
    ↓
OpenCV reads video frames
    ↓
Face detection using Haar Cascade or MTCNN
    ↓
Emotion model predicts emotion
    ↓
Display emotion summary


Option 1: Use pre-trained emotion model
Emotion labels can be:

Angry
Disgust
Fear
Happy
Sad
Surprise
Neutral


Option 2: Train our own emotion model

This is more advanced. We need dataset like FER2013, train CNN model, save model, then use it for video prediction. We can do this later after the basic project works.

For our step-by-step project, I suggest:

Step 1: Create folder structure
Step 2: Create requirements.txt
Step 3: Create video upload UI
Step 4: Read video and extract frames
Step 5: Detect face from frames
Step 6: Predict emotion from face
Step 7: Aggregate frame emotions
Step 8: Show final result on UI


video-emotion-detection/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
│
├── src/
│   ├── __init__.py
│   ├── video_processor.py
│   ├── face_detector.py
│   ├── emotion_predictor.py
│   └── result_aggregator.py
│
├── models/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
└── utils/
    ├── __init__.py
    └── helpers.py


For this first version, we are using DeepFace because it already gives us a pre-trained emotion detection model. So we do not need to train our own CNN model right now.

Purpose of these libraries:

streamlit        → For creating video upload UI
opencv-python    → For reading video and extracting frames
numpy            → For image/frame array processing
pandas           → For result summary table
Pillow           → For image handling
matplotlib       → For emotion chart later
deepface         → For pre-trained emotion detection
tf-keras         → Required by DeepFace in some TensorFlow versions



video-emotion-detection/
│
├── training/
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── data_preprocessing.py
│
├── dataset/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── surprise/
│   │   └── neutral/
│   │
│   └── test/
│       ├── angry/
│       ├── disgust/
│       ├── fear/
│       ├── happy/
│       ├── sad/
│       ├── surprise/
│       └── neutral/
│
└── models/
    └── emotion_model.keras

Our Level 2 steps will be:

Step 1: Download and arrange emotion dataset
Step 2: Create training folder
Step 3: Build CNN model
Step 4: Train model on facial emotion images
Step 5: Save trained model
Step 6: Test model on single image
Step 7: Replace DeepFace prediction with our own model
Step 8: Use this model in uploaded video emotion analyzer

One thing to understand clearly: even if we train our own model, we still need face detection separately.

So final pipeline will be:

Video
  ↓
Extract frames
  ↓
Detect face
  ↓
Crop face
  ↓
Pass cropped face to our trained CNN model
  ↓
Predict emotion


Now important dataset point: for training our own model, we need facial emotion images arranged class-wise. We can use FER2013-style dataset, where folders are already divided like:
train/angry
train/happy
train/sad
test/angry
test/happy
test/sad



Best dataset for this project:

FER2013 facial emotion dataset

After downloading and extracting, it usually already has folders like:

train/
test/

and inside them:

angry
disgust
fear
happy
neutral
sad
surprise

Then copy those folders into your project:

Video_emotion_analyzer/dataset/train/
Video_emotion_analyzer/dataset/test/



Video_emotion_analyzer/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── video_processor.py
│   ├── face_detector.py
│   ├── emotion_predictor.py
│   ├── custom_emotion_predictor.py
│   └── result_aggregator.py
│
├── training/
│   ├── __init__.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── check_dataset.py
│   └── predict_single_image.py
│
├── models/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
└── dataset/
    └── .gitkeep


    Do not push these:

venv/
__pycache__/
dataset/train/
dataset/test/
outputs/frames/
outputs/faces/
uploads/*.mp4
models/emotion_model.keras   # optional, only push if small enough