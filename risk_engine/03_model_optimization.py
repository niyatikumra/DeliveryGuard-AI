import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)
from sklearn.inspection import permutation_importance

df = pd.read_csv(
    "data/synthetic/baseline_results.csv"
)

features = [
    "gps_mismatch_m",
    "dwell_time_sec",
    "otp_verified",
    "gps_accuracy_m"
]

X = df[features]
y = df["is_fake_delivery"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = joblib.load(
    "models/random_forest.pkl"
)

probabilities = model.predict_proba(X_val)[:, 1]

print("Random Forest loaded successfully!")
print("Validation records:", len(X_val))
results = pd.read_csv(
    "docs/model_comparison.csv"
)

metrics = results.set_index("Model")[
    ["Precision", "Recall", "F1"]
]

metrics.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("DeliveryGuard AI - Model Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "docs/model_comparison.png",
    dpi=300
)

plt.close()

print("\nModel comparison graph saved")
importance = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

plt.figure(figsize=(9, 5))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("DeliveryGuard AI - Feature Importance")
plt.tight_layout()

plt.savefig(
    "docs/feature_importance.png",
    dpi=300
)

plt.close()

importance_df.to_csv(
    "docs/feature_importance.csv",
    index=False
)
threshold_results = []

for threshold in np.arange(0.10, 0.96, 0.05):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions
        ),
        "F1": f1_score(
            y_val, predictions
        ),
        "False_Positive_Rate": fp / (fp + tn),
        "Fraud_Detected": tp,
        "Fraud_Missed": fn,
        "Wrongly_Flagged": fp
    })

threshold_df = pd.DataFrame(
    threshold_results
)

print("\nThreshold Comparison:")
print(
    threshold_df.round(4).to_string(index=False)
)

threshold_df.to_csv(
    "docs/threshold_comparison.csv",
    index=False
)
eligible = threshold_df[
    (threshold_df["Recall"] >= 0.90)
    & (threshold_df["False_Positive_Rate"] <= 0.02)
]

if not eligible.empty:

    best = eligible.sort_values(
        "F1",
        ascending=False
    ).iloc[0]

    targets_met = True

else:

    best = threshold_df.sort_values(
        "F1",
        ascending=False
    ).iloc[0]

    targets_met = False

print("\nSelected Threshold:")
print(best.to_string())

print("\nPerformance targets met:", targets_met)

config = {
    "model": "random_forest",
    "threshold": float(best["Threshold"]),
    "features": features,
    "validation_recall": float(best["Recall"]),
    "validation_precision": float(best["Precision"]),
    "validation_f1": float(best["F1"]),
    "validation_fpr": float(
        best["False_Positive_Rate"]
    ),
    "targets_met": targets_met
}

with open(
    "models/risk_config.json", "w"
) as file:
    json.dump(config, file, indent=4)


plt.figure(figsize=(10, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    label="Precision"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    label="Recall"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F1"],
    label="F1-score"
)

plt.axvline(
    best["Threshold"],
    linestyle="--",
    label="Selected threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("DeliveryGuard AI - Threshold Optimization")
plt.legend()
plt.tight_layout()

plt.savefig(
    "docs/threshold_optimization.png",
    dpi=300
)

plt.close()

print("\nOptimization completed successfully!")