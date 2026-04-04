"""
IEC-104 Anomaly Detection - Random Forest Supervised Benchmark
==============================================================
Trains a Random Forest classifier on the full labelled training set
(normal + attack) and evaluates binary classification on the test set.
Serves as a supervised upper-bound benchmark for comparison against
unsupervised models (Isolation Forest, Autoencoder, etc.).

Usage:
    python model_random_forest.py

Inputs:  data/processed/custom_iec104/*.npy
Outputs: outputs/random_forest/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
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
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "random_forest")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,       # let trees grow fully
    "min_samples_split": 2,
    "class_weight": "balanced",  # handle 400 normal vs 4400 attack imbalance
    "random_state": 42,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# 2. Load processed data
# ---------------------------------------------------------------------------
print("Loading processed data...")
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
feature_names = np.load(os.path.join(DATA_DIR, "feature_names.npy"), allow_pickle=True)

print(f"  X_train: {X_train.shape}  (normal: {(y_train==0).sum()}, attack: {(y_train==1).sum()})")
print(f"  X_test:  {X_test.shape}  (normal: {(y_test==0).sum()}, attack: {(y_test==1).sum()})")
print(f"  Features: {len(feature_names)}")

# ---------------------------------------------------------------------------
# 3. Train Random Forest
# ---------------------------------------------------------------------------
print(f"\nTraining Random Forest ({RF_PARAMS['n_estimators']} trees)...")
rf = RandomForestClassifier(**RF_PARAMS)
rf.fit(X_train, y_train)

joblib.dump(rf, os.path.join(OUTPUT_DIR, "random_forest_model.joblib"))
print("  Model saved.")

# ---------------------------------------------------------------------------
# 4. Predict on test set
# ---------------------------------------------------------------------------
print("\nPredicting on test set...")
y_pred = rf.predict(X_test)

print(f"  Predicted normal: {(y_pred == 0).sum()}")
print(f"  Predicted attack: {(y_pred == 1).sum()}")

# ---------------------------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix:")
print(f"  TN={tn:5d}  FP={fp:5d}")
print(f"  FN={fn:5d}  TP={tp:5d}")

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print(f"\nClassification Report:")
report = classification_report(y_test, y_pred, target_names=["Normal", "Attack"])
print(report)

# Save metrics
with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
    f.write("Random Forest - IEC-104 Anomaly Detection (Supervised Benchmark)\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Training samples: {X_train.shape[0]} (normal: {(y_train==0).sum()}, attack: {(y_train==1).sum()})\n")
    f.write(f"Test samples: {X_test.shape[0]} (normal: {(y_test==0).sum()}, attack: {(y_test==1).sum()})\n")
    f.write(f"Features: {len(feature_names)}\n\n")
    f.write(f"Hyperparameters: {RF_PARAMS}\n\n")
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

# --- Confusion Matrix ---
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Attack"])
disp.plot(ax=ax, cmap="Greens", values_format="d")
ax.set_title("Random Forest - Confusion Matrix\nIEC-104 Anomaly Detection")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close(fig)
print("  Saved confusion_matrix.png")

# --- Top 15 Feature Importances ---
importances = rf.feature_importances_
top_k = 15
top_idx = np.argsort(importances)[-top_k:]  # ascending order for horizontal bar chart
top_names = feature_names[top_idx]
top_values = importances[top_idx]

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(range(top_k), top_values, color="#4CAF50", edgecolor="white")
ax.set_yticks(range(top_k))
ax.set_yticklabels(top_names, fontsize=9)
ax.set_xlabel("Feature Importance (Gini)")
ax.set_title(f"Random Forest - Top {top_k} Feature Importances\nIEC-104 Anomaly Detection")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "feature_importances.png"), dpi=150)
plt.close(fig)
print("  Saved feature_importances.png")

# Save full feature importance ranking to CSV
importance_df_data = sorted(
    zip(feature_names, importances), key=lambda x: x[1], reverse=True
)
with open(os.path.join(OUTPUT_DIR, "feature_importances.csv"), "w") as f:
    f.write("rank,feature,importance\n")
    for rank, (name, imp) in enumerate(importance_df_data, 1):
        f.write(f"{rank},{name},{imp:.6f}\n")
print("  Saved feature_importances.csv")

# ---------------------------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print(f"  random_forest_model.joblib - trained model")
print(f"  metrics.txt                - evaluation metrics")
print(f"  confusion_matrix.png       - confusion matrix plot")
print(f"  feature_importances.png    - top {top_k} features plot")
print(f"  feature_importances.csv    - full feature ranking")
