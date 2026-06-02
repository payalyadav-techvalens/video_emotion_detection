import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


TEST_DIR = "dataset/test"
MODEL_PATH = "models/emotion_model.keras"

IMG_SIZE = 48
BATCH_SIZE = 32


def test_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Please train the model first."
        )

    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(f"Test dataset folder not found: {TEST_DIR}")

    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    test_data = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    if test_data.samples == 0:
        raise ValueError(
            "No test images found. Please add images inside dataset/test/class_name folders."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(test_data)

    print("Model Testing Completed")
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("Class indices:")
    print(test_data.class_indices)


if __name__ == "__main__":
    test_model()