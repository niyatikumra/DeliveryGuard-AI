import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

df = pd.read_csv(
    "data/processed/base_deliveries.csv"
)

print("Base dataset loaded:", df.shape)

df = df.sample(
    n=min(10000, len(df)),
    random_state=42
).reset_index(drop=True)

print("Simulation dataset shape:", df.shape)
df["order_id"] = [
    f"DG{i:06d}"
    for i in range(1, len(df) + 1)
]

df["rider_id"] = [
    f"RIDER_{i:04d}"
    for i in rng.integers(1, 501, len(df))
]

df["customer_id"] = [
    f"CUST_{i:06d}"
    for i in range(1, len(df) + 1)
]

print("\nAnonymous identities generated")
print("Total orders:", df["order_id"].nunique())
print("Total riders:", df["rider_id"].nunique())
scenarios = [
    "normal_delivery",
    "fake_delivery",
    "gps_error",
    "otp_issue",
    "customer_false_claim"
]

probabilities = [
    0.80,
    0.08,
    0.05,
    0.04,
    0.03
]

df["delivery_scenario"] = rng.choice(
    scenarios,
    size=len(df),
    p=probabilities
)

print("\nDelivery scenario distribution:")
print(df["delivery_scenario"].value_counts())
df["is_fake_delivery"] = (
    df["delivery_scenario"] == "fake_delivery"
).astype(int)

df["is_false_customer_claim"] = (
    df["delivery_scenario"] == "customer_false_claim"
).astype(int)

df["actual_delivery_received"] = (
    df["delivery_scenario"] != "fake_delivery"
).astype(int)

df["marked_delivered"] = 1

print("\nFake delivery distribution:")
print(df["is_fake_delivery"].value_counts())

print("\nFake delivery percentage:")
print(df["is_fake_delivery"].mean() * 100)
selected_columns = [
    "order_id",
    "rider_id",
    "customer_id",
    "delivery_distance_km",
    "delivery_time_min",
    "weather_conditions",
    "road_traffic_density",
    "delivery_scenario",
    "is_fake_delivery",
    "is_false_customer_claim",
    "actual_delivery_received",
    "marked_delivered"
]

df = df[selected_columns].copy()

df.to_csv(
    "data/synthetic/simulated_deliveries.csv",
    index=False
)

print("\nFinal simulation dataset shape:")
print(df.shape)

print("\nSample synthetic records:")
print(df.head())

print("\nSynthetic dataset saved successfully!")