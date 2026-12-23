import pandas as pd
import numpy as np

rng = np.random.default_rng(43)

df = pd.read_csv(
    "data/synthetic/simulated_deliveries.csv"
)

print("Dataset loaded:", df.shape)

scenario = df["delivery_scenario"]
gps_parameters = {
    "normal_delivery": (35, 30),
    "fake_delivery": (350, 250),
    "gps_error": (280, 200),
    "otp_issue": (45, 40),
    "customer_false_claim": (40, 35)
}

df["gps_mismatch_m"] = 0.0

for name, (mean, std) in gps_parameters.items():

    mask = scenario == name

    df.loc[mask, "gps_mismatch_m"] = rng.normal(
        mean, std, mask.sum()
    )

df["gps_mismatch_m"] = (
    df["gps_mismatch_m"]
    .clip(lower=0)
    .round(2)
)

print("\nGPS mismatch generated")
dwell_parameters = {
    "normal_delivery": (100, 45),
    "fake_delivery": (25, 30),
    "gps_error": (75, 50),
    "otp_issue": (110, 50),
    "customer_false_claim": (95, 45)
}

df["dwell_time_sec"] = 0.0

for name, (mean, std) in dwell_parameters.items():

    mask = scenario == name

    df.loc[mask, "dwell_time_sec"] = rng.normal(
        mean, std, mask.sum()
    )

df["dwell_time_sec"] = (
    df["dwell_time_sec"]
    .clip(lower=0)
    .round()
    .astype(int)
)

print("\nDwell time generated")
otp_probabilities = {
    "normal_delivery": 0.94,
    "fake_delivery": 0.20,
    "gps_error": 0.88,
    "otp_issue": 0.10,
    "customer_false_claim": 0.92
}

otp_probability = scenario.map(
    otp_probabilities
)

df["otp_verified"] = (
    rng.random(len(df)) < otp_probability
).astype(int)


accuracy_parameters = {
    "normal_delivery": (15, 10),
    "fake_delivery": (25, 20),
    "gps_error": (120, 70),
    "otp_issue": (20, 15),
    "customer_false_claim": (18, 12)
}

df["gps_accuracy_m"] = 0.0

for name, (mean, std) in accuracy_parameters.items():

    mask = scenario == name

    df.loc[mask, "gps_accuracy_m"] = rng.normal(
        mean, std, mask.sum()
    )

df["gps_accuracy_m"] = (
    df["gps_accuracy_m"]
    .clip(lower=3)
    .round(2)
)

print("\nOTP status and GPS accuracy generated")
response_probabilities = {
    "normal_delivery": [0.90, 0.02, 0.08],
    "fake_delivery": [0.05, 0.85, 0.10],
    "gps_error": [0.88, 0.03, 0.09],
    "otp_issue": [0.87, 0.03, 0.10],
    "customer_false_claim": [0.05, 0.90, 0.05]
}

df["customer_response"] = "no_response"

for name, probabilities in response_probabilities.items():

    mask = scenario == name

    df.loc[mask, "customer_response"] = rng.choice(
        ["yes", "no", "no_response"],
        size=mask.sum(),
        p=probabilities
    )

print("\nCustomer response distribution:")
print(df["customer_response"].value_counts())

signals = [
    "gps_mismatch_m",
    "dwell_time_sec",
    "otp_verified",
    "gps_accuracy_m"
]

print("\nAverage signals by scenario:")
print(
    df.groupby("delivery_scenario")[signals]
    .mean()
    .round(2)
    .to_string()
)

df.to_csv(
    "data/synthetic/verification_dataset.csv",
    index=False
)

print("\nFinal dataset shape:", df.shape)

print("\nVerification dataset saved successfully!")