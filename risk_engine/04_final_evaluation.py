import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

test = pd.read_csv(
    "data/synthetic/heldout_test.csv"
)

model = joblib.load(
    "models/random_forest.pkl"
)

with open("models/risk_config.json") as file:
    config = json.load(file)

features = config["features"]
threshold = config["threshold"]

X_test = test[features]
y_test = test["is_fake_delivery"]

print("Test dataset loaded:", test.shape)
print("Selected threshold:", threshold)
print("Testing records:", len(X_test))
test["risk_probability"] = (
    model.predict_proba(X_test)[:, 1]
)

test["predicted_fake"] = (
    test["risk_probability"] >= threshold
).astype(int)

print("\nFinal Classification Report:")

print(
    classification_report(
        y_test,
        test["predicted_fake"],
        target_names=[
            "Genuine Delivery",
            "Fake Delivery"
        ],
        zero_division=0
    )
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test["predicted_fake"],
    labels=[0, 1]
).ravel()

final_metrics = {
    "Accuracy": accuracy_score(
        y_test, test["predicted_fake"]
    ),
    "Precision": precision_score(
        y_test, test["predicted_fake"],
        zero_division=0
    ),
    "Recall": recall_score(
        y_test, test["predicted_fake"]
    ),
    "F1": f1_score(
        y_test, test["predicted_fake"]
    ),
    "Average_Precision": average_precision_score(
        y_test, test["risk_probability"]
    ),
    "False_Positive_Rate": fp / (fp + tn),
    "Fraud_Detected": tp,
    "Fraud_Missed": fn,
    "Wrongly_Flagged": fp
}

print("\nFinal Test Metrics:")

print(
    pd.Series(final_metrics)
    .round(4)
    .to_string()
)

pd.DataFrame([final_metrics]).to_csv(
    "docs/final_test_metrics.csv",
    index=False
)
matrix = confusion_matrix(
    y_test,
    test["predicted_fake"],
    labels=[0, 1]
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Genuine", "Fake"],
    yticklabels=["Genuine", "Fake"]
)

plt.xlabel("Predicted Delivery")
plt.ylabel("Actual Delivery")
plt.title("DeliveryGuard AI - Final Test Results")

plt.tight_layout()

plt.savefig(
    "docs/final_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nFinal confusion matrix saved")
scenario_results = (
    test.groupby("delivery_scenario")
    .agg(
        Total_Orders=("order_id", "count"),
        Flagged_Orders=("predicted_fake", "sum"),
        Average_Risk=("risk_probability", "mean")
    )
    .reset_index()
)

scenario_results["Flag_Rate"] = (
    scenario_results["Flagged_Orders"]
    / scenario_results["Total_Orders"]
)

print("\nScenario-wise Evaluation:")

print(
    scenario_results.round(4)
    .to_string(index=False)
)

scenario_results.to_csv(
    "docs/scenario_evaluation.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=scenario_results,
    x="Flag_Rate",
    y="delivery_scenario"
)

plt.xlim(0, 1)
plt.title("Risk Flag Rate by Delivery Scenario")
plt.xlabel("Proportion of Orders Flagged")
plt.ylabel("Delivery Scenario")

plt.tight_layout()

plt.savefig(
    "docs/scenario_evaluation.png",
    dpi=300
)

plt.close()
rng = np.random.default_rng(44)

stress_results = []

for noise in [0, 25, 50, 100, 200]:

    X_stress = X_test.copy()

    X_stress["gps_mismatch_m"] = (
        X_stress["gps_mismatch_m"]
        + rng.normal(0, noise, len(X_stress))
    ).clip(lower=0)

    stress_predictions = (
        model.predict_proba(X_stress)[:, 1]
        >= threshold
    ).astype(int)

    stn, sfp, sfn, stp = confusion_matrix(
        y_test,
        stress_predictions,
        labels=[0, 1]
    ).ravel()

    stress_results.append({
        "GPS_Noise_m": noise,
        "Precision": precision_score(
            y_test,
            stress_predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            stress_predictions
        ),
        "F1": f1_score(
            y_test,
            stress_predictions
        ),
        "False_Positive_Rate": sfp / (sfp + stn)
    })

stress_df = pd.DataFrame(stress_results)

print("\nGPS Stress Test Results:")

print(
    stress_df.round(4)
    .to_string(index=False)
)

stress_df.to_csv(
    "docs/gps_stress_test.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.plot(
    stress_df["GPS_Noise_m"],
    stress_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    stress_df["GPS_Noise_m"],
    stress_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    stress_df["GPS_Noise_m"],
    stress_df["False_Positive_Rate"],
    marker="o",
    label="False Positive Rate"
)

plt.xlabel("Additional GPS Noise (metres)")
plt.ylabel("Score")
plt.title("DeliveryGuard AI - GPS Stress Test")
plt.legend()
plt.tight_layout()

plt.savefig(
    "docs/gps_stress_test.png",
    dpi=300
)

plt.close()

test.to_csv(
    "data/synthetic/final_test_results.csv",
    index=False
)

print("\nFinal evaluation completed successfully!")