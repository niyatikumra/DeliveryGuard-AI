import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

df = pd.read_csv(
    "data/synthetic/baseline_results.csv"
)

print("Development dataset loaded:", df.shape)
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

print("\nTraining data:", X_train.shape)
print("Validation data:", X_val.shape)
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    ))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\nLogistic Regression trained successfully!")
random_forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_val)

print("\nRandom Forest trained successfully!")
def evaluate_model(name, actual, predicted, scores):
    
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(actual, predicted),
        "F1": f1_score(actual, predicted),
        "Average_Precision": average_precision_score(
            actual, scores
        ),
        "False_Positive_Rate": fp / (fp + tn),
        "Fraud_Detected": tp,
        "Fraud_Missed": fn,
        "Wrongly_Flagged": fp
    }


baseline_predictions = df.loc[
    X_val.index, "predicted_fake"
]

baseline_scores = df.loc[
    X_val.index, "risk_score"
]

results = pd.DataFrame([
    evaluate_model(
        "Rule-Based",
        y_val,
        baseline_predictions,
        baseline_scores
    ),
    evaluate_model(
        "Logistic Regression",
        y_val,
        logistic_predictions,
        logistic_model.predict_proba(X_val)[:, 1]
    ),
    evaluate_model(
        "Random Forest",
        y_val,
        rf_predictions,
        random_forest.predict_proba(X_val)[:, 1]
    )
])

print("\nModel Comparison:")
print(results.round(4).to_string(index=False))

results.to_csv(
    "docs/model_comparison.csv",
    index=False
)

joblib.dump(
    logistic_model,
    "models/logistic_regression.pkl"
)

joblib.dump(
    random_forest,
    "models/random_forest.pkl"
)

print("\nModels saved successfully!")