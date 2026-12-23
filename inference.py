
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = Path("models/best_model.keras")

IMG_SIZE = (224, 224)

CLASSES = ["Standing", "Walking"]

# Use 0 for webcam
# Or provide an MP4 video path
VIDEO_SOURCE = 0

# For webcam, use:
# VIDEO_SOURCE = 0


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully!")

    return model


# ==========================================
# 3. PREDICT ACTIVITY
# ==========================================

def predict_activity(model, frame):

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Resize image
    resized_frame = cv2.resize(
        rgb_frame,
        IMG_SIZE
    )

    # Convert to NumPy array
    image_array = np.array(
        resized_frame,
        dtype=np.float32
    )

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # MobileNetV2 preprocessing
    image_array = preprocess_input(
        image_array
    )

    # Model prediction
    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # Convert probability to class
    if prediction >= 0.5:

        activity = "Walking"
        confidence = prediction

    else:

        activity = "Standing"
        confidence = 1 - prediction

    return activity, confidence


# ==========================================
# 4. VIDEO INFERENCE
# ==========================================


def run_inference(model):

    cap = cv2.VideoCapture(VIDEO_SOURCE)

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video: {VIDEO_SOURCE}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    delay = max(1, int(1000 / fps))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("\nVideo inference started!")
    print("Video FPS:", fps)
    print("Total frames:", total_frames)

    frame_count = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_count += 1

        activity, confidence = predict_activity(
            model, frame
        )

        label = (
            f"Activity: {activity} "
            f"({confidence * 100:.2f}%)"
        )

        color = (
            (0, 255, 0)
            if activity == "Walking"
            else (255, 165, 0)
        )

        cv2.putText(
            frame,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Human Activity Classification",
            frame
        )

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\nVideo inference completed!")
    print("Processed frames:", frame_count)

    if frame_count == 0:
        print("ERROR: No video frames were processed.")


# ==========================================
# 5. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)

    print("HUMAN ACTIVITY CLASSIFICATION")

    print("VIDEO INFERENCE")

    print("=" * 50)

    # Load trained model
    model = load_model()

    # Run inference
    run_inference(model)


if __name__ == "__main__":

    main()
