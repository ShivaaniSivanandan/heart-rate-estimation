import os
import tempfile
import zipfile

import pandas as pd

from scipy.io import loadmat
from scipy.signal import find_peaks


def generate_labels(
    pulseox_zip_path: str,
    output_csv_path: str,
    window_seconds: int = 5,
):
    """
    Generate BPM labels from PulseOX.zip

    Output CSV:
    start_sec,end_sec,bpm
    """

    with tempfile.TemporaryDirectory() as temp_dir:

        with zipfile.ZipFile(pulseox_zip_path, "r") as zip_ref:
            zip_ref.extractall(temp_dir)

        mat_path = os.path.join(
            temp_dir,
            "PulseOX",
            "pulseOx.mat",
        )

        mat = loadmat(mat_path)

        signal = mat["pulseOxRecord"].flatten()
        time = mat["pulseOxTime"].flatten()

        labels = []

        start_time = time[0]
        end_time = time[-1]

        current_start = start_time

        while current_start + window_seconds <= end_time:

            current_end = current_start + window_seconds

            mask = (
                (time >= current_start)
                & (time < current_end)
            )

            window_signal = signal[mask]
            window_time = time[mask]

            peaks, _ = find_peaks(
                window_signal,
                distance=30,
            )

            duration = (
                window_time[-1]
                - window_time[0]
            )

            bpm = (
                len(peaks)
                / duration
            ) * 60

            labels.append(
                {
                    "start_sec":
                        current_start - start_time,
                    "end_sec":
                        current_end - start_time,
                    "bpm":
                        round(bpm, 2),
                }
            )

            current_start += window_seconds

    labels_df = pd.DataFrame(labels)

    os.makedirs(
        os.path.dirname(output_csv_path),
        exist_ok=True,
    )

    labels_df.to_csv(
        output_csv_path,
        index=False,
    )

    print(
        f"Saved labels: {output_csv_path}"
    )

    return labels_df


def generate_dataset_index(
    labels_csv_path: str,
    output_csv_path: str,
    fps: int = 60,
):
    """
    Convert labels.csv into frame index mapping

    Output CSV:
    window_id,start_sec,end_sec,bpm,start_frame,end_frame
    """

    labels = pd.read_csv(
        labels_csv_path
    )

    rows = []

    for idx, row in labels.iterrows():

        start_frame = (
            int(row["start_sec"] * fps)
            + 1
        )

        end_frame = (
            int(row["end_sec"] * fps)
        )

        rows.append(
            {
                "window_id": idx,
                "start_sec": row["start_sec"],
                "end_sec": row["end_sec"],
                "bpm": row["bpm"],
                "start_frame": start_frame,
                "end_frame": end_frame,
            }
        )

    dataset_index = pd.DataFrame(rows)

    dataset_index.to_csv(
        output_csv_path,
        index=False,
    )

    print(
        f"Saved dataset index: {output_csv_path}"
    )

    return dataset_index