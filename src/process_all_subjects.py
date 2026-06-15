from pathlib import Path

from utils.pulseox import (
    generate_labels,
    generate_dataset_index,
)

from utils.nir import (
    build_training_samples,
)

DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
PROCESSED_DIR = Path("processed")

subjects = [
    f"Subject{i}"
    for i in range(1, 6)
]

conditions = [
    "driving_still_940",
    "driving_small_motion_940",
]

for subject in subjects:

    for condition in conditions:

        print(
            f"\nProcessing "
            f"{subject} | {condition}"
        )

        subject_dir = (
            DATA_DIR /
            subject /
            condition
        )

        pulseox_zip = (
            subject_dir /
            "PulseOX.zip"
        )

        nir_zip = (
            subject_dir /
            "NIR.zip"
        )

        if not pulseox_zip.exists():

            print(
                f"Skipping {subject} "
                f"{condition} "
                f"(PulseOX missing)"
            )

            continue

        if not nir_zip.exists():

            print(
                f"Skipping {subject} "
                f"{condition} "
                f"(NIR missing)"
            )

            continue

        label_name = (
            f"{subject}_{condition}"
        )

        labels_csv = (
            RESULTS_DIR /
            f"{label_name}_labels.csv"
        )

        index_csv = (
            RESULTS_DIR /
            f"{label_name}_dataset_index.csv"
        )

        output_dir = (
            PROCESSED_DIR /
            label_name
        )

        generate_labels(
            str(pulseox_zip),
            str(labels_csv),
            window_seconds=5,
        )

        generate_dataset_index(
            str(labels_csv),
            str(index_csv),
            fps=60,
        )

        build_training_samples(
            str(nir_zip),
            str(index_csv),
            str(output_dir),
            frame_interval=2,
            num_frames=30,
        )

print("\nAll Processing Complete")