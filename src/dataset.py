from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset


class HeartRateDataset(Dataset):

    def __init__(
        self,
        processed_root: str,
    ):

        self.processed_root = Path(
            processed_root
        )

        self.samples = []

        subject_dirs = sorted(
            [
                d
                for d in self.processed_root.iterdir()
                if d.is_dir()
            ]
        )

        for subject_dir in subject_dirs:

            metadata_path = (
                subject_dir /
                "metadata.csv"
            )

            if not metadata_path.exists():
                continue

            metadata = pd.read_csv(
                metadata_path
            )

            for _, row in metadata.iterrows():

                self.samples.append(
                    {
                        "sample_path":
                            subject_dir /
                            f"{row['sample_id']}.npy",
                        "bpm":
                            row["bpm"],
                    }
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(
        self,
        idx,
    ):

        sample = self.samples[idx]

        frames = np.load(
            sample["sample_path"]
        )

        frames = (
            torch.tensor(
                frames,
                dtype=torch.float32,
            )
            / 255.0
        )

        frames = frames.unsqueeze(1)

        bpm = torch.tensor(
            sample["bpm"],
            dtype=torch.float32,
        )

        return frames, bpm