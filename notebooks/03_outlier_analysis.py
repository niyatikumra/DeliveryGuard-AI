import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(
    "data/processed/cleaned_deliveries.csv"
)

print("Dataset loaded:", df.shape)
plt.figure(figsize=(10, 5))

sns.boxplot(x=df["delivery_distance_km"])

plt.title("Delivery Distance Before Outlier Treatment")
plt.xlabel("Distance (km)")
plt.tight_layout()

plt.savefig("docs/distance_before_cleaning.png")
plt.show()
Q1 = df["delivery_distance_km"].quantile(0.25)
Q3 = df["delivery_distance_km"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["delivery_distance_km"] < lower_bound)
    | (df["delivery_distance_km"] > upper_bound)
]

print("\nQ1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)
print("Total statistical outliers:", len(outliers))
MAX_DISTANCE_KM = 30

valid_region = (
    df["restaurant_latitude"].between(6, 38)
    & df["restaurant_longitude"].between(68, 98)
    & df["delivery_location_latitude"].between(6, 38)
    & df["delivery_location_longitude"].between(68, 98)
)

valid_distance = df["delivery_distance_km"].between(
    0.001, MAX_DISTANCE_KM
)

print("\nRecords outside region:",
      (~valid_region).sum())

print("Records outside distance limit:",
      (~valid_distance).sum())

df_clean = df[
    valid_region & valid_distance
].copy()

print("\nRecords before filtering:", len(df))
print("Records after filtering:", len(df_clean))
print("Records removed:", len(df) - len(df_clean))

print("\nUpdated distance statistics:")
print(df_clean["delivery_distance_km"].describe())
plt.figure(figsize=(10, 5))

sns.histplot(
    df_clean["delivery_distance_km"],
    bins=30,
    kde=True
)

plt.title("Delivery Distance After Outlier Treatment")
plt.xlabel("Distance (km)")
plt.ylabel("Number of Deliveries")
plt.tight_layout()

plt.savefig("docs/distance_after_cleaning.png")
plt.show()

df_clean.to_csv(
    "data/processed/base_deliveries.csv",
    index=False
)

print("\nBase dataset saved successfully!")