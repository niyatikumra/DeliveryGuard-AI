import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/deliveries.csv")

print("Original dataset shape:", df.shape)
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ", "_")

df = df.rename(columns={
    "time_ord erd": "time_ordered",
    "time_orderd": "time_ordered",
    "time_taken_(min)": "delivery_time_min"
})

print("\nUpdated column names:")
print(df.columns.tolist())
text_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for col in text_columns:
    df[col] = df[col].str.strip()

df = df.replace(
    ["NaN", "nan", "NULL", "None", ""],
    np.nan
)

print("\nText values cleaned successfully")
invalid_gps = (
    ~df["restaurant_latitude"].between(-90, 90)
    | ~df["restaurant_longitude"].between(-180, 180)
    | ~df["delivery_location_latitude"].between(-90, 90)
    | ~df["delivery_location_longitude"].between(-180, 180)
    | (df["restaurant_latitude"] == 0)
    | (df["restaurant_longitude"] == 0)
    | (df["delivery_location_latitude"] == 0)
    | (df["delivery_location_longitude"] == 0)
)

print("\nInvalid or suspicious GPS records:")
print(invalid_gps.sum())
report = pd.DataFrame({
    "data_type": df.dtypes.astype(str),
    "missing_values": df.isnull().sum(),
    "missing_percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print("\nData Quality Report:")
print(report)

report.to_csv("data/processed/data_quality_report.csv")

print("\nData quality report saved successfully!")
df = df.loc[~invalid_gps].copy()

print("\nShape after GPS cleaning:")
print(df.shape)
numerical_columns = [
    "delivery_person_age",
    "delivery_person_ratings",
    "multiple_deliveries"
]

for col in numerical_columns:
    df[col + "_missing"] = df[col].isna().astype(int)

    df[col] = df[col].fillna(df[col].median())

print("\nNumerical missing values handled")
categorical_columns = [
    "weather_conditions",
    "road_traffic_density",
    "festival",
    "city"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

print("\nCategorical missing values handled")
def haversine(lat1, lon1, lat2, lon2):
    
    earth_radius = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius * c


df["delivery_distance_km"] = haversine(
    df["restaurant_latitude"],
    df["restaurant_longitude"],
    df["delivery_location_latitude"],
    df["delivery_location_longitude"]
)

df["delivery_distance_km"] = (
    df["delivery_distance_km"].round(3)
)

print("\nDelivery distance statistics:")
print(df["delivery_distance_km"].describe())
print("\nFinal dataset shape:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

df.to_csv(
    "data/processed/cleaned_deliveries.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")