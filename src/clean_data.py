from pathlib import Path
import pandas as pd


# Define file paths
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# Load datasets
df = pd.read_csv(RAW_DIR / "telemetry.csv")
incidents = pd.read_csv(RAW_DIR / "incidents.csv")


# Convert timestamps
df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

incidents["incident_time"] = pd.to_datetime(
    incidents["incident_time"], utc=True
)


# Display initial information
print("Original records:", len(df))
print("Missing values before cleaning:", df.isnull().sum().sum())


# Check and remove duplicates
duplicates = df.duplicated(
    subset=["server_id", "timestamp"]
).sum()

print("Duplicate records:", duplicates)

df = df.drop_duplicates(
    subset=["server_id", "timestamp"]
)

incidents = incidents.drop_duplicates()


# Sort chronologically
df = df.sort_values(
    ["server_id", "timestamp"]
).reset_index(drop=True)

incidents = incidents.sort_values(
    ["server_id", "incident_time"]
).reset_index(drop=True)


# Validate percentage ranges
percentage_columns = [
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "packet_loss_pct"
]

for col in percentage_columns:
    df[col] = df[col].clip(0, 100)

df["latency_ms"] = df["latency_ms"].clip(lower=0)


# Handle missing values
sensor_columns = [
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "latency_ms"
]

# Preserve information about missing readings
for col in sensor_columns:
    df[col + "_missing"] = df[col].isna().astype(int)


# Forward fill using previous readings of each server
df[sensor_columns] = (
    df.groupby("server_id")[sensor_columns].ffill()
)


# Validate hourly intervals
gaps = (
    df.groupby("server_id")["timestamp"]
    .diff()
    .dropna()
    .ne(pd.Timedelta(hours=1))
    .sum()
)

print("Unexpected time gaps:", gaps)


# Final validation
print("\n========== CLEANING RESULTS ==========")

print("Total records:", len(df))
print("Total servers:", df["server_id"].nunique())
print("Total incidents:", len(incidents))

print("Remaining missing values:", df.isnull().sum().sum())

print("\nMissing values by column:")
print(df.isnull().sum())


# Save cleaned datasets
df.to_csv(
    PROCESSED_DIR / "telemetry_cleaned.csv",
    index=False
)

incidents.to_csv(
    PROCESSED_DIR / "incidents_cleaned.csv",
    index=False
)

print("\nData cleaning completed successfully!")