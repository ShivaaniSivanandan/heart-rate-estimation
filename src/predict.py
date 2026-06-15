import pandas as pd
import torch

from src.dataset import HeartRateDataset
from src.model import HeartRateRegressor

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

dataset = HeartRateDataset("processed")

model = HeartRateRegressor().to(device)

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device
    )
)

model.eval()

results = []

with torch.no_grad():

    for i in range(len(dataset)):

        frames, bpm = dataset[i]

        prediction = model(
            frames.unsqueeze(0).to(device)
        ).item()

        results.append({
            "actual": float(bpm),
            "predicted": prediction
        })

df = pd.DataFrame(results)

df.to_csv(
    "results/predictions.csv",
    index=False
)

print(df.head())

print(
    "\nSaved: results/predictions.csv"
)