import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "results/predictions.csv"
)

plt.figure(figsize=(8, 6))

plt.scatter(
    df["actual"],
    df["predicted"]
)

min_bpm = min(
    df["actual"].min(),
    df["predicted"].min()
)

max_bpm = max(
    df["actual"].max(),
    df["predicted"].max()
)

plt.plot(
    [min_bpm, max_bpm],
    [min_bpm, max_bpm]
)

plt.xlabel("Actual BPM")
plt.ylabel("Predicted BPM")

plt.title(
    "Actual vs Predicted Heart Rate"
)

plt.tight_layout()

plt.savefig(
    "results/actual_vs_predicted.png"
)

print(
    "Saved: results/actual_vs_predicted.png"
)