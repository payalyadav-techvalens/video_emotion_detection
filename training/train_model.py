import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models


# Paths
TRAIN_DIR = "dataset\\train"
TEST_DIR = "dataset\\test"
MODEL_SAVE_PATH = "models\\emotion_model.keras"


# Image settings
IMG_SIZE = 48
BATCH_SIZE = 32
EPOCHS = 20


def build_emotion_model(num_classes):
    """
    Create CNN model for emotion classification.
    """

    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model():
    """
    Train CNN emotion model using folder-based dataset.
    """

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"Training directory not found: {TRAIN_DIR}")

    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(f"Testing directory not found: {TEST_DIR}")

    os.makedirs("models", exist_ok=True)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    train_data = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    test_data = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    print("Class indices:")
    print(train_data.class_indices)

    num_classes = len(train_data.class_indices)

    model = build_emotion_model(num_classes)

    model.summary()

    history = model.fit(
        train_data,
        validation_data=test_data,
        epochs=EPOCHS
    )

    model.save(MODEL_SAVE_PATH)

    print(f"Model saved successfully at: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()