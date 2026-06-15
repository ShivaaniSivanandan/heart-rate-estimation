import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def build_training_samples(
    nir_zip_path: str,
    dataset_index_csv: str,
    output_dir: str,
    frame_interval: int = 2,
    num_frames: int = 30,
):
    """
    Generate training samples from NIR.zip

    Output:
        sample_000.npy
        sample_001.npy
        ...
        metadata.csv
    """

    index_df = pd.read_csv(
        dataset_index_csv
    )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = []

    with zipfile.ZipFile(
        nir_zip_path,
        "r",
    ) as z:
        
        pgm_files = sorted(
            [
                f
                for f in z.namelist()
                if f.endswith(".pgm")
            ]
        )

        for _, row in index_df.iterrows():

            sample_id = (
                f"sample_{int(row['window_id']):03d}"
            )

            start_frame = int(
                row["start_frame"]
            )

            frames = []

            for i in range(num_frames):

                frame_idx = (
                    start_frame - 1
                    + (i * frame_interval)
                )

                if frame_idx >= len(pgm_files):
                    break

                frame_name = pgm_files[
                    frame_idx
                ]

                image_bytes = z.read(
                    frame_name
                )

                image_array = np.frombuffer(
                    image_bytes,
                    np.uint8,
                )

                img = cv2.imdecode(
                    image_array,
                    cv2.IMREAD_UNCHANGED,
                )

                img = cv2.normalize(
                    img,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX,
                )

                img = img.astype(
                    np.uint8
                )

                img = cv2.resize(
                    img,
                    (128, 128),
                )

                frames.append(img)

            frames = np.array(frames)

            np.save(
                output_dir /
                f"{sample_id}.npy",
                frames,
            )

            metadata.append(
                {
                    "sample_id": sample_id,
                    "bpm": row["bpm"],
                }
            )

    metadata_df = pd.DataFrame(
        metadata
    )

    metadata_df.to_csv(
        output_dir / "metadata.csv",
        index=False,
    )

    print(
        f"Generated {len(metadata_df)} samples"
    )

    return metadata_df