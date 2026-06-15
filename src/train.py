# src/train.py

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

from torch.utils.data import (
    DataLoader,
    random_split,
)

from src.dataset import HeartRateDataset
from src.model import HeartRateRegressor

# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Hyperparameters
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-3


# Device
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"\nUsing Device: {device}")


# Dataset
dataset = HeartRateDataset("processed")

print(f"Dataset Size: {len(dataset)}")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED),
)

print(f"Train Samples: {len(train_dataset)}")
print(f"Validation Samples: {len(val_dataset)}")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# Model
model = HeartRateRegressor().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# Training
best_val_loss = float("inf")

history = []

for epoch in range(EPOCHS):

    # Train
    model.train()

    train_loss = 0.0

    for frames, bpm in train_loader:

        frames = frames.to(device)
        bpm = bpm.to(device)

        optimizer.zero_grad()

        predictions = model(frames)

        loss = criterion(
            predictions,
            bpm,
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()

    val_loss = 0.0

    y_true = []
    y_pred = []

    with torch.no_grad():

        for frames, bpm in val_loader:

            frames = frames.to(device)
            bpm = bpm.to(device)

            predictions = model(frames)

            loss = criterion(
                predictions,
                bpm,
            )

            val_loss += loss.item()

            y_true.extend(
                bpm.cpu().numpy()
            )

            y_pred.extend(
                predictions.cpu().numpy()
            )

    val_loss /= len(val_loader)

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )


    # Save Best Model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "best_model.pth",
        )

    history.append(
        {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "mae": mae,
            "rmse": rmse,
        }
    )

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f}"
    )


# Final Results
print("\nTraining Complete")

best_epoch = min(
    history,
    key=lambda x: x["val_loss"]
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    "results/training_history.csv",
    index=False
)

print(
    "\nSaved: results/training_history.csv"
)

print("\nBest Validation Metrics")

print(
    f"Epoch: {best_epoch['epoch']}"
)

print(
    f"Validation Loss: "
    f"{best_epoch['val_loss']:.4f}"
)

print(
    f"MAE: "
    f"{best_epoch['mae']:.4f}"
)

print(
    f"RMSE: "
    f"{best_epoch['rmse']:.4f}"
)

print("\nSaved Model: best_model.pth")