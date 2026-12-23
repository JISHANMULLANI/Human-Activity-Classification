

import cv2
import csv
import random
from pathlib import Path
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("extracted_frames")

CLASSES = ["Standing", "Walking"]

TRAIN_IMAGES = 80
VALIDATION_IMAGES = 20

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ==========================================
# 2. VERIFY VIDEO
# ==========================================

def verify_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or frame_count <= 0:
        cap.release()
        return None

    duration = frame_count / fps

    success, frame = cap.read()

    cap.release()

    if not success or frame is None:
        return None

    return {
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration": round(duration, 2),
        "width": width,
        "height": height
    }


# ==========================================
# 3. COLLECT AND VERIFY VIDEOS
# ==========================================

def collect_videos():

    valid_videos = {
        class_name: []
        for class_name in CLASSES
    }

    report = []

    for class_name in CLASSES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Folder not found: {class_dir}"
            )

        videos = sorted(class_dir.glob("*.mp4"))

        print(f"\nChecking {class_name} videos...")

        for video_path in videos:

            info = verify_video(video_path)

            if info is None:

                print(f"INVALID: {video_path.name}")
                status = "Invalid"

            else:

                print(f"VALID: {video_path.name}")
                status = "Valid"

                valid_videos[class_name].append(
                    video_path
                )

            report.append({
                "class": class_name,
                "video": video_path.name,
                "status": status,
                "fps": info["fps"] if info else "",
                "frame_count": info["frame_count"] if info else "",
                "duration": info["duration"] if info else "",
                "width": info["width"] if info else "",
                "height": info["height"] if info else ""
            })

    return valid_videos, report


# ==========================================
# 4. SPLIT VIDEOS
# ==========================================

def split_videos(valid_videos):

    split_data = {
        "train": {},
        "validation": {}
    }

    for class_name, videos in valid_videos.items():

        if len(videos) < 2:
            raise ValueError(
                f"At least 2 valid {class_name} videos required."
            )

        videos = videos.copy()

        random.shuffle(videos)

        split_index = int(
            len(videos) * TRAIN_RATIO
        )

        split_index = max(
            1,
            min(split_index, len(videos) - 1)
        )

        split_data["train"][class_name] = (
            videos[:split_index]
        )

        split_data["validation"][class_name] = (
            videos[split_index:]
        )

        print(f"\n{class_name} video split:")
        print(
            "Training videos:",
            len(split_data["train"][class_name])
        )

        print(
            "Validation videos:",
            len(split_data["validation"][class_name])
        )

    return split_data


# ==========================================
# 5. EXTRACT FRAMES FROM VIDEO
# ==========================================

def extract_video_frames(
    video_path,
    output_folder,
    max_images
):

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or total_frames <= 0:
        cap.release()
        return 0

    # Select evenly distributed frame indices
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        max_images,
        dtype=int
    )

    extracted_count = 0

    video_name = video_path.stem

    for index, frame_index in enumerate(frame_indices):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success or frame is None:
            continue

        frame_name = (
            f"{video_name}_{index + 1:03d}.jpg"
        )

        frame_path = output_folder / frame_name

        if cv2.imwrite(str(frame_path), frame):

            extracted_count += 1

    cap.release()

    print(
        f"{video_name}: "
        f"{extracted_count}/{max_images} frames extracted"
    )

    return extracted_count


# ==========================================
# 6. PROCESS DATASET
# ==========================================

def process_dataset(split_data):

    required_images = {
        "train": TRAIN_IMAGES,
        "validation": VALIDATION_IMAGES
    }

    total_frames = {
        "train": 0,
        "validation": 0
    }

    for split_name, class_data in split_data.items():

        for class_name, videos in class_data.items():

            output_folder = (
                OUTPUT_DIR /
                split_name /
                class_name
            )

            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            target = required_images[split_name]

            print(
                f"\nProcessing {split_name}/{class_name}"
            )

            # Distribute requested frames across videos
            base_count, remainder = divmod(
                target,
                len(videos)
            )

            class_count = 0

            for i, video_path in enumerate(videos):

                image_count = (
                    base_count +
                    (1 if i < remainder else 0)
                )

                if image_count == 0:
                    continue

                count = extract_video_frames(
                    video_path,
                    output_folder,
                    image_count
                )

                class_count += count

            print(
                f"{class_name}: "
                f"{class_count}/{target} images"
            )

            if class_count != target:

                raise RuntimeError(
                    f"Could not extract exactly {target} "
                    f"images for {split_name}/{class_name}. "
                    f"Extracted: {class_count}"
                )

            total_frames[split_name] += class_count

    return total_frames


# ==========================================
# 7. SAVE VIDEO REPORT
# ==========================================

def save_report(report):

    report_path = OUTPUT_DIR / "dataset_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "class",
            "video",
            "status",
            "fps",
            "frame_count",
            "duration",
            "width",
            "height"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(report)

    print(f"\nReport saved: {report_path}")


# ==========================================
# 8. VERIFY FINAL IMAGE COUNTS
# ==========================================

def verify_final_dataset():

    print("\nFINAL DATASET VERIFICATION")
    print("-" * 40)

    expected = {
        "train": TRAIN_IMAGES,
        "validation": VALIDATION_IMAGES
    }

    for split_name in expected:

        for class_name in CLASSES:

            folder = (
                OUTPUT_DIR /
                split_name /
                class_name
            )

            images = list(folder.glob("*.jpg"))

            count = len(images)

            print(
                f"{split_name}/{class_name}: "
                f"{count} images"
            )

            if count != expected[split_name]:

                raise RuntimeError(
                    f"Incorrect image count in {folder}"
                )

    print("\nDataset verification successful!")
    print("Total images: 200")


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("HUMAN ACTIVITY CLASSIFICATION")
    print("DATASET VERIFICATION AND FRAME EXTRACTION")
    print("=" * 50)

    # Prevent old images from mixing with new images
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

        raise FileExistsError(
            "extracted_frames folder is not empty. "
            "Please remove or rename it before running again."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 1: Verify videos
    valid_videos, report = collect_videos()

    # Step 2: Save report
    save_report(report)

    # Step 3: Split videos
    split_data = split_videos(valid_videos)

    # Step 4: Extract frames
    total_frames = process_dataset(split_data)

    # Step 5: Verify output
    verify_final_dataset()

    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)

    print(
        "Training images:",
        total_frames["train"]
    )

    print(
        "Validation images:",
        total_frames["validation"]
    )

    print(
        "Total images:",
        sum(total_frames.values())
    )


if __name__ == "__main__":
    main()
