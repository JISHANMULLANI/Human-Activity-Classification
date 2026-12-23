# Human Activity Classification using Deep Learning

A computer vision project that classifies human activity into two
categories: **Standing** and **Walking** using a **MobileNetV2 transfer
learning model**. The project uses TensorFlow/Keras for model training
and evaluation, and OpenCV for video and webcam inference.

## Project Objective

Develop a deep learning model to identify whether a person is standing
or walking. The trained model can process individual video frames from
a live webcam stream.

## Technologies Used

-   Python
-   TensorFlow / Keras
-   MobileNetV2
-   OpenCV
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Dataset

The assessment specifies a dataset of approximately 100 images per
class. The prepared dataset contains **200 images in total**, with 100
images for each class.

  Dataset split     Standing   Walking     Total
  --------------- ---------- --------- ---------
  Training                80        80       160
  Validation              20        20        40
  **Total**          **100**   **100**   **200**

The original source data consists of MP4 videos. Frames were extracted
from the videos and organized into class folders.

### Dataset structure

``` text
extracted_frames/
├── train/
│   ├── Standing/
│   └── Walking/
└── validation/
    ├── Standing/
    └── Walking/
```

### Dataset verification

The verification output confirms the required class counts and the total
of 200 images.

![Dataset verification](assets/dataset_verification.webp)

## Image Preprocessing

-   Images are resized to **224 × 224** pixels.
-   Images are loaded in batches of 16.
-   MobileNetV2 preprocessing is applied, scaling pixel values to the
    range expected by the pretrained network.
-   The dataset contains two classes: `Standing` and `Walking`.

![Dataset preprocessing and batch
verification](assets/dataset_preprocessing.webp)

## Model Architecture

The project uses **MobileNetV2**, a pretrained convolutional neural
network, as the feature extraction backbone.

The classification head consists of:

1.  MobileNetV2 feature extractor
2.  Global Average Pooling 2D
3.  Dropout
4.  Dense output layer with one unit for binary classification

The model uses a sigmoid output to estimate the probability of the
`Walking` class. A probability threshold of 0.5 is used to select
between `Standing` and `Walking`.

![Model summary](assets/model_summary.webp)

## Model Training

The model was trained for up to 20 epochs. The best model checkpoint was
saved based on validation loss.

![Training accuracy](assets/training_accuracy.png)

![Training loss](assets/training_loss.webp)

Training completed successfully, and the trained model was saved in the
`models/` directory.

![Training completed](assets/training_completed.png)

## Model Evaluation

The model was evaluated using the 40-image validation set.

### Evaluation metrics

  Metric            Result
  ----------- ------------
  Accuracy      **87.50%**
  Precision     **89.47%**
  Recall        **85.00%**
  F1-score      **87.18%**

### Classification report

  Class                    Precision   Recall     F1-score   Support
  ---------------------- ----------- -------- ------------ ---------
  Standing                    0.8571   0.9000       0.8780        20
  Walking                     0.8947   0.8500       0.8718        20
  **Overall accuracy**                          **0.8750**    **40**

### Confusion matrix

Rows represent actual labels and columns represent predicted labels.

  Actual / Predicted     Standing   Walking
  -------------------- ---------- ---------
  Standing                     18         2
  Walking                       3        17

![Confusion matrix](assets/confusion_matrix.webp)

![Evaluation report](assets/evaluation_report.webp)

**Note:** The validation set is small (40 images), so these results are
an initial evaluation. Performance on new people, camera angles,
backgrounds, and lighting conditions may differ. Webcam predictions
should be tested separately.

## Video and Webcam Inference

OpenCV reads frames from an MP4 file or a webcam. Each frame is resized
and preprocessed before being passed to the trained model. The predicted
activity and confidence are displayed on the video.

To select a source in `inference.py`:

``` python
# Use the default webcam
VIDEO_SOURCE = 0

# Or use an MP4 file
VIDEO_SOURCE = r"path\to\your\video.mp4"
```

Run inference:

``` bash
python inference.py
```

Press **Q** to close the video window.

![Video inference execution](assets/video_inference.webp)

> The inference screenshot documents the execution output. For a
> complete demonstration, verify that the OpenCV window displays the
> activity label over the video frames.

## Project Structure

``` text
Human_Activity_Classification/
├── dataset/
│   ├── Standing/             # Original Standing MP4 videos
│   └── Walking/              # Original Walking MP4 videos
├── extracted_frames/
│   ├── train/
│   │   ├── Standing/
│   │   └── Walking/
│   └── validation/
│       ├── Standing/
│       └── Walking/
├── models/
│   ├── best_model.keras
│   └── human_activity_model.keras
├── results/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── extract_frames.py
├── train.py
├── evaluate.py
├── inference.py
├── requirements.txt
└── README.md
```

*The exact filenames in your local project may vary depending on your
implementation.*

## Installation

1.  Clone the repository:

    ``` bash
    git clone <your-repository-url>
    cd Human_Activity_Classification
    ```

2.  Create and activate a virtual environment (recommended):

    ``` bash
    python -m venv venv
    ```

    Windows:

    ``` bash
    venv\Scripts\activate
    ```

3.  Install dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

    If you do not have a `requirements.txt` yet, install the main
    packages:

    ``` bash
    pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn
    ```

## Run the Project

Run the scripts in this order:

``` bash
python extract_frames.py
python train.py
python evaluate.py
python inference.py
```

If the dataset has already been prepared and the model has already been
trained, run only the evaluation or inference script as needed.

## Current Results and Future Improvements

The current model achieved **87.50% validation accuracy** on the
prepared validation set.

Possible future improvements:

-   Add more varied training examples if the assessment dataset limit
    permits.
-   Test on unseen videos and different webcam environments.
-   Apply carefully selected data augmentation during training without
    adding extra source images to the dataset.
-   Explore temporal information across consecutive frames to better
    distinguish movement from a static pose.
-   Add prediction smoothing to reduce rapid label changes in live
    inference.

## Author

**MD.jishan**

## License

Add a license if you intend to distribute or reuse this project
publicly.
