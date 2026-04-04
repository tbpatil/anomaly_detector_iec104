"""
IEC-104 Anomaly Detection - Isolation Forest Baseline
=====================================================
Trains an Isolation Forest on normal-only IEC-104 traffic and evaluates
its ability to detect 11 attack types as anomalies.

Usage:
    python model_isolation_forest.py

Inputs:  data/processed/custom_iec104/*.npy
Outputs: outputs/isolation_forest/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)
import joblib

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed", "custom_iec104")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "isolation_forest")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Isolation Forest hyperparameters
# contamination="auto" uses the paper's default threshold (offset of -0.5)
# We set it explicitly to 0.0 since training data is 100% normal
IF_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.01,  # expect ~1% false-positive rate on normal data
    "max_samples": "auto",
    "random_state": 42,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# 2. Load processed data
# ---------------------------------------------------------------------------
print("Loading processed data...")
X_train_normal = np.load(os.path.join(DATA_DIR, "X_train_normal.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
feature_names = np.load(os.path.join(DATA_DIR, "feature_names.npy"), allow_pickle=True)

print(f"  X_train_normal: {X_train_normal.shape} (normal-only, for training)")
print(f"  X_test:         {X_test.shape}")
print(f"  y_test:         normal={( y_test == 0).sum()}, attack={(y_test == 1).sum()}")

# ---------------------------------------------------------------------------
# 3. Train Isolation Forest on normal data only
# ---------------------------------------------------------------------------
# Isolation Forest learns the structure of normal data. At inference time,
# samples that are "easy to isolate" (short average path length in random
# trees) are flagged as anomalies — they don't fit the learned normal pattern.
print(f"\nTraining Isolation Forest on {X_train_normal.shape[0]} normal samples...")
print(f"  Parameters: {IF_PARAMS}")

iforest = IsolationForest(**IF_PARAMS)
iforest.fit(X_train_normal)

joblib.dump(iforest, os.path.join(OUTPUT_DIR, "isolation_forest_model.joblib"))
print("  Model saved.")

# ---------------------------------------------------------------------------
# 4. Predict on test set
# ---------------------------------------------------------------------------
# IsolationForest.predict() returns: +1 = inlier (normal), -1 = outlier (anomaly)
# IsolationForest.score_samples() returns anomaly scores (lower = more anomalous)
print("\nPredicting on test set...")
raw_predictions = iforest.predict(X_test)
anomaly_scores = iforest.score_samples(X_test)

# Convert to binary: normal=0, anomaly=1
y_pred = (raw_predictions == -1).astype(int)

print(f"  Predicted normal: {(y_pred == 0).sum()}")
print(f"  Predicted anomaly: {(y_pred == 1).sum()}")

# ---------------------------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix:")
print(f"  TN={tn:5d}  FP={fp:5d}")
print(f"  FN={fn:5d}  TP={tp:5d}")

# Metrics (positive class = 1 = attack/anomaly)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nPrecision: {precision:.4f}  (of predicted anomalies, how many are real attacks)")
print(f"Recall:    {recall:.4f}  (of real attacks, how many were detected)")
print(f"F1 Score:  {f1:.4f}")

print(f"\nClassification Report:")
report = classification_report(y_test, y_pred, target_names=["Normal", "Attack"])
print(report)

# Save metrics to text file
with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
    f.write("Isolation Forest - IEC-104 Anomaly Detection\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Training samples (normal only): {X_train_normal.shape[0]}\n")
    f.write(f"Test samples: {X_test.shape[0]} (normal: {(y_test==0).sum()}, attack: {(y_test==1).sum()})\n")
    f.write(f"Features: {X_train_normal.shape[1]}\n\n")
    f.write(f"Hyperparameters: {IF_PARAMS}\n\n")
    f.write(f"Confusion Matrix:\n")
    f.write(f"  TN={tn}  FP={fp}\n")
    f.write(f"  FN={fn}  TP={tp}\n\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall:    {recall:.4f}\n")
    f.write(f"F1 Score:  {f1:.4f}\n\n")
    f.write(f"Classification Report:\n{report}\n")

print(f"Metrics saved to {OUTPUT_DIR}/metrics.txt")

# ---------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------

# --- Confusion Matrix Heatmap ---
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"])
disp.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Isolation Forest - Confusion Matrix\nIEC-104 Anomaly Detection")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close(fig)
print("  Saved confusion_matrix.png")

# --- Anomaly Score Distribution ---
# Lower scores = more anomalous. We expect attack samples to cluster at lower scores.
scores_normal = anomaly_scores[y_test == 0]
scores_attack = anomaly_scores[y_test == 1]

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(scores_normal, bins=50, alpha=0.7, label=f"Normal (n={len(scores_normal)})", color="#2196F3")
ax.hist(scores_attack, bins=50, alpha=0.7, label=f"Attack (n={len(scores_attack)})", color="#F44336")

# Mark the decision threshold (where predict flips from +1 to -1)
threshold = iforest.offset_
ax.axvline(x=-threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold ({-threshold:.3f})")

ax.set_xlabel("Anomaly Score (lower = more anomalous)")
ax.set_ylabel("Count")
ax.set_title("Isolation Forest - Anomaly Score Distribution\nNormal vs Attack Traffic")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "anomaly_score_distribution.png"), dpi=150)
plt.close(fig)
print("  Saved anomaly_score_distribution.png")

# ---------------------------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print(f"  isolation_forest_model.joblib  - trained model")
print(f"  metrics.txt                    - evaluation metrics")
print(f"  confusion_matrix.png           - confusion matrix plot")
print(f"  anomaly_score_distribution.png - score histogram")
