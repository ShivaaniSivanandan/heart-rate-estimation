# Remote Heart Rate Estimation from Near-Infrared Facial Video

## Overview

This project presents an end-to-end deep learning pipeline for estimating heart rate (BPM) from Near-Infrared (NIR) facial video captured in a driving environment.

The solution utilizes synchronized Pulse Oximeter recordings as ground truth and NIR facial imagery as input. A deep learning model based on ResNet18 and Temporal Attention is trained to predict heart rate directly from NIR image sequences.

The project covers the complete machine learning lifecycle including:

- Data ingestion and preprocessing
- Ground truth label generation
- Training sample creation
- Deep learning model development
- Model training and evaluation
- Performance analysis and visualization

---

## Problem Statement

Heart rate monitoring traditionally requires wearable sensors or contact-based devices such as pulse oximeters and ECG systems.

The objective of this project is to develop a non-contact heart rate estimation system capable of predicting BPM directly from Near-Infrared facial video recordings.

Such systems have potential applications in:

- Driver monitoring systems
- Healthcare monitoring
- Remote patient observation
- Human physiological sensing
- Smart vehicle safety systems

---

## Dataset

### Dataset Used

**MR-NIRP Car Dataset**

The dataset contains:

- Near-Infrared (NIR) facial video recordings
- Pulse Oximeter measurements
- Multiple driving conditions
- Multiple human subjects

### Experimental Configuration

| Parameter | Value |
|------------|---------|
| Subjects Used | 5 |
| Conditions Used | Driving Still (940nm), Driving Small Motion (940nm) |
| Window Size | 5 Seconds |
| Frames Per Sample | 30 |
| Total Samples | 456 |

---

## Project Architecture

![Architecture](docs/architecture.png)

---

## Data Processing Pipeline

### 1. Ground Truth BPM Generation

Pulse Oximeter recordings are extracted from PulseOX.zip files.

Processing steps:

- Extract pulseOx.mat
- Read pulse waveform
- Detect heartbeat peaks
- Compute BPM for fixed windows
- Generate ground truth labels

Output:

```text
SubjectX_labels.csv
```

---

### 2. Dataset Index Creation

Generated BPM labels are converted into frame ranges corresponding to each temporal window.

Output:

```text
SubjectX_dataset_index.csv
```

---

### 3. NIR Frame Sampling & Preprocessing

NIR frames are extracted directly from NIR.zip archives.

Processing steps:

- Frame sampling
- Resize to 128×128
- Intensity normalization
- Temporal sequence generation

---

### 4. Training Sample Generation

For every BPM window:

- 30 frames are sampled
- Frames are stacked into a temporal sequence
- BPM label is attached

Final sample shape:

```python
(30, 1, 128, 128)
```

---

## Model Architecture

The proposed model consists of three major components.

### ResNet18 Backbone

Purpose:

- Spatial feature extraction
- Facial representation learning

Input:

```python
(30, 1, 128, 128)
```

Output:

```python
Frame-level feature vectors
```

---

### Temporal Attention Layer

Purpose:

- Learn the importance of individual frames
- Aggregate temporal information

Benefits:

- Focuses on informative frames
- Improves sequence representation

---

### Regression Head

Purpose:

- Predict continuous BPM values

Output:

```python
Predicted Heart Rate (BPM)
```

---

## Training Configuration

| Parameter | Value |
|------------|---------|
| Framework | PyTorch |
| Backbone | ResNet18 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Epochs | 30 |
| Train Split | 80% |
| Validation Split | 20% |
| Device | Apple MPS |

---

## Experimental Results

### Experiment 1

**Driving Still (940nm)**

| Metric | Value |
|----------|----------|
| Dataset Size | 222 |
| MAE | 7.46 BPM |
| RMSE | 8.89 BPM |

Observation:

- Predictions showed regression-to-the-mean behavior.
- Limited prediction diversity.

---

### Experiment 2

**Driving Still + Driving Small Motion (940nm)**

| Metric | Value |
|----------|----------|
| Dataset Size | 456 |
| MAE | 7.23 BPM |
| RMSE | 9.38 BPM |
| Best Epoch | 28 |

Observation:

- Improved prediction diversity
- Better robustness across motion conditions
- More stable generalization

---

## Evaluation Metrics

### Mean Absolute Error (MAE)

Measures average absolute prediction error.

```text
MAE = 7.23 BPM
```

---

### Root Mean Squared Error (RMSE)

Measures magnitude of prediction error.

```text
RMSE = 9.38 BPM
```

---

## Results Visualization

### Actual vs Predicted BPM

![Actual vs Predicted](results/actual_vs_predicted.png)

Observations:

- Positive correlation between actual and predicted BPM.
- Model captures overall heart rate trends.
- Prediction range remains somewhat compressed compared to ground truth.

---

### Training and Validation Loss

![Loss Curve](results/loss_curve.png)

Observations:

- Stable convergence.
- No significant overfitting.
- Consistent validation performance.

---

## Key Findings

### Initial Observation

Using only the Driving Still condition:

- Model predictions tended toward dataset mean BPM values.
- Limited prediction variability.

### Improvement Strategy

To improve generalization:

- Added Driving Small Motion condition.
- Increased dataset size from 222 to 456 samples.

### Outcome

- Improved prediction diversity.
- Better temporal representation.
- More robust model behavior.

---

## Limitations

Current limitations include:

1. No explicit facial ROI extraction.
2. Random train-validation split rather than subject-independent validation.
3. Limited number of subjects.
4. Prediction range remains compressed compared to full BPM range.
5. Dataset size remains relatively small for deep learning applications.

---

## Future Work

Potential improvements:

1. Face detection and facial ROI extraction.
2. Subject-independent evaluation.
3. Transformer-based temporal modeling.
4. Additional driving conditions.
5. Increased number of subjects.
6. Larger temporal context windows.
7. Advanced physiological signal extraction techniques.

---

## Repository Structure

```text
heart-rate-estimation/

├── docs/
│   └── architecture.png
│
├── results/
│
├── src/
│   ├── utils/
│   │   ├── pulseox.py
│   │   └── nir.py
│   │
│   ├── dataset.py
│   ├── model.py
│   ├── process_all_subjects.py
│   ├── train.py
│   ├── predict.py
│   ├── plot_predictions.py
│   └── plot_loss.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Reproducibility

### Data Processing

```bash
python src/process_all_subjects.py
```

### Training

```bash
python src/train.py
```

### Generate Predictions

```bash
python src/predict.py
```

### Generate Evaluation Plots

```bash
python src/plot_predictions.py
python src/plot_loss.py
```

---

## Conclusion

This project demonstrates an end-to-end deep learning approach for remote heart rate estimation using Near-Infrared facial video.

The proposed solution successfully integrates physiological signal processing, computer vision, temporal attention mechanisms, and deep learning-based regression to estimate heart rate in driving environments. Experimental results demonstrate the feasibility of non-contact heart rate estimation while highlighting opportunities for future improvements in robustness and generalization.