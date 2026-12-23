import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

df = pd.read_csv(
    "data/synthetic/verification_dataset.csv"
)

print("Dataset loaded:", df.shape)

development, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["is_fake_delivery"]
)

df = development.copy()

print("Development records:", len(df))
print("Reserved test records:", len(test))
df["risk_score"] = 0

gps_risk = (
    (df["gps_mismatch_m"] > 150)
    & (df["gps_accuracy_m"] <= 50)
)

df.loc[gps_risk, "risk_score"] += 35

df.loc[
    df["dwell_time_sec"] < 30,
    "risk_score"
] += 30

df.loc[
    df["otp_verified"] == 0,
    "risk_score"
] += 25

moderate_dwell = (
    (df["dwell_time_sec"] >= 30)
    & (df["dwell_time_sec"] < 60)
)

df.loc[
    moderate_dwell,
    "risk_score"
] += 10

print("\nRisk score statistics:")
print(df["risk_score"].describe())
df["risk_level"] = pd.cut(
    df["risk_score"],
    bins=[-1, 29, 59, 100],
    labels=["Low", "Medium", "High"]
)

df["predicted_fake"] = (
    df["risk_score"] >= 60
).astype(int)

print("\nRisk level distribution:")
print(df["risk_level"].value_counts())
y_true = df["is_fake_delivery"]
y_pred = df["predicted_fake"]

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Genuine Delivery",
            "Fake Delivery"
        ],
        zero_division=0
    )
)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred
).ravel()

print("\nFake deliveries detected:", tp)
print("Fake deliveries missed:", fn)
print("Genuine deliveries wrongly flagged:", fp)

print(
    "False positive rate:",
    round(fp / (fp + tn) * 100, 2),
    "%"
)
df.to_csv(
    "data/synthetic/baseline_results.csv",
    index=False
)

test.to_csv(
    "data/synthetic/heldout_test.csv",
    index=False
)

print("\nBaseline results saved successfully!")
print("Final development dataset shape:", df.shape)