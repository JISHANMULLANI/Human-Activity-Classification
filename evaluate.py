
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = Path("extracted_frames")
MODEL_PATH = Path("models/best_model.keras")
RESULTS_DIR = Path("results")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

CLASSES = ["Standing", "Walking"]

VALIDATION_DIR = DATASET_DIR / "validation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD VALIDATION DATASET
# ==========================================

def load_validation_dataset():

    dataset = tf.keras.utils.image_dataset_from_directory(

        VALIDATION_DIR,

        labels="inferred",

        label_mode="binary",

        class_names=CLASSES,

        image_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=False

    )

    # MobileNetV2 preprocessing
    dataset = dataset.map(

        lambda images, labels: (
            preprocess_input(images),
            labels
        ),

        num_parallel_calls=tf.data.AUTOTUNE

    )

    return dataset.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

def load_trained_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("\nTrained model loaded successfully!")

    return model


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(model, dataset):

    y_true = []
    y_pred = []

    for images, labels in dataset:

        # Predict probabilities
        predictions = model.predict(
            images,
            verbose=0
        )

        # Convert probabilities into class labels
        predicted_labels = (
            predictions.ravel() >= 0.5
        ).astype(int)

        y_true.extend(
            labels.numpy().ravel().astype(int)
        )

        y_pred.extend(
            predicted_labels
        )

    return np.array(y_true), np.array(y_pred)


# ==========================================
# 5. CALCULATE EVALUATION METRICS
# ==========================================

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    print("\nMODEL EVALUATION RESULTS")
    print("=" * 45)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nPercentage Results")

    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")

    return accuracy


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

def display_classification_report(y_true, y_pred):

    report = classification_report(

        y_true,

        y_pred,

        target_names=CLASSES,

        digits=4,

        zero_division=0

    )

    print("\nCLASSIFICATION REPORT")
    print("=" * 45)

    print(report)

    report_path = (
        RESULTS_DIR / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("Classification report saved!")


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    )

    print("\nCONFUSION MATRIX")
    print(cm)

    plt.figure(figsize=(7, 5))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=CLASSES,

        yticklabels=CLASSES

    )

    plt.title("Human Activity Classification")

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png"
    )

    plt.show()


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)

    print("HUMAN ACTIVITY CLASSIFICATION")

    print("MODEL EVALUATION")

    print("=" * 50)

    # Load validation dataset
    dataset = load_validation_dataset()

    # Load trained model
    model = load_trained_model()

    # Generate predictions
    y_true, y_pred = generate_predictions(
        model,
        dataset
    )

    # Calculate metrics
    calculate_metrics(
        y_true,
        y_pred
    )

    # Classification report
    display_classification_report(
        y_true,
        y_pred
    )

    # Confusion matrix
    plot_confusion_matrix(
        y_true,
        y_pred
    )

    print("\nMODEL EVALUATION COMPLETED!")
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":

    main()
