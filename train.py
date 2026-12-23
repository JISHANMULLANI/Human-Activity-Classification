


import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)

from tensorflow.keras.models import Model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = Path("extracted_frames")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

CLASSES = ["Standing", "Walking"]

TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TRAINING DATASET
# ==========================================

def load_training_dataset():

    dataset = tf.keras.utils.image_dataset_from_directory(

        TRAIN_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED

    )

    return dataset


# ==========================================
# 3. LOAD VALIDATION DATASET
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

    return dataset


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_dataset(dataset):

    dataset = dataset.map(

        lambda images, labels: (
            preprocess_input(images),
            labels
        ),

        num_parallel_calls=tf.data.AUTOTUNE

    )

    dataset = dataset.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# 5. BUILD MOBILENETV2 MODEL
# ==========================================

def build_model():

    print("\nBuilding MobileNetV2 model...")

    base_model = MobileNetV2(

        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)

    )

    # Freeze pretrained layers
    base_model.trainable = False

    inputs = Input(shape=(224, 224, 3))

    x = base_model(inputs, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.2)(x)

    outputs = Dense(
        1,
        activation="sigmoid"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    return model


# ==========================================
# 6. COMPILE MODEL
# ==========================================

def compile_model(model):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        loss="binary_crossentropy",

        metrics=["accuracy"]

    )

    print("\nModel compiled successfully!")

    return model


# ==========================================
# 7. TRAINING CALLBACKS
# ==========================================

def get_callbacks():

    checkpoint = ModelCheckpoint(

        filepath=str(
            MODEL_DIR / "best_model.keras"
        ),

        monitor="val_loss",

        save_best_only=True,

        mode="min",

        verbose=1

    )

    early_stopping = EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True,

        verbose=1

    )

    return [
        checkpoint,
        early_stopping
    ]


# ==========================================
# 8. PLOT TRAINING RESULTS
# ==========================================

def plot_training_history(history):

    # Accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Model Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()

    plt.grid(True)

    plt.savefig(
        RESULTS_DIR / "accuracy.png"
    )

    plt.show()

    # Loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Model Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.savefig(
        RESULTS_DIR / "loss.png"
    )

    plt.show()


# ==========================================
# 9. MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 50)

    print("HUMAN ACTIVITY CLASSIFICATION")

    print("MOBILENETV2 MODEL TRAINING")

    print("=" * 50)

    # Load datasets
    train_dataset = load_training_dataset()

    validation_dataset = load_validation_dataset()

    # Preprocess images
    train_dataset = preprocess_dataset(
        train_dataset
    )

    validation_dataset = preprocess_dataset(
        validation_dataset
    )

    # Build model
    model = build_model()

    # Compile model
    model = compile_model(model)

    # Display architecture
    model.summary()

    # Training callbacks
    callbacks = get_callbacks()

    print("\nStarting model training...")

    # Train model
    history = model.fit(

        train_dataset,

        validation_data=validation_dataset,

        epochs=EPOCHS,

        callbacks=callbacks

    )

    # Save final model with best restored weights
    final_model_path = (
        MODEL_DIR / "human_activity_model.keras"
    )

    model.save(final_model_path)

    print("\nModel saved successfully!")

    print("Model path:", final_model_path)

    # Plot training graphs
    plot_training_history(history)

    print("\nTRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":

    main()
