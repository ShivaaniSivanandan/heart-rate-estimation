import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "results/training_history.csv"
)

df = df[df["epoch"] > 1]

plt.figure(figsize=(8, 6))

plt.plot(
    df["epoch"],
    df["train_loss"],
    label="Train Loss"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Training and Validation Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "results/loss_curve.png"
)

print(
    "Saved: results/loss_curve.png"
)