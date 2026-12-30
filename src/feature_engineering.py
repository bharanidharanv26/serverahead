from pathlib import Path
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA = BASE_DIR / "data" / "processed"

KEY = ["server_id", "timestamp"]

TARGET = "failure_next_6h"


# ==========================================
# 2. LOAD CLEANED DATASETS
# ==========================================

df = pd.read_csv(
    DATA / "telemetry_cleaned.csv",
    parse_dates=["timestamp"]
)

log = pd.read_csv(
    DATA / "incidents_cleaned.csv",
    parse_dates=["incident_time"]
)

df = df.sort_values(KEY).reset_index(drop=True)

print("========== SERVERAHEAD ==========")
print("Original dataset shape:", df.shape)
print("Total incidents:", len(log))


# ==========================================
# 3. VALIDATE HOURLY DATA
# ==========================================

hour = pd.Timedelta(hours=1)

start = df["timestamp"].min()

assert df["server_id"].nunique() == 20

assert df.groupby("server_id").size().eq(2160).all()

assert df.groupby("server_id")["timestamp"].min().eq(start).all()

gaps = df.groupby("server_id")["timestamp"].diff().dropna()

assert gaps.eq(hour).all(), "Check for missing or duplicate hours"

print("Hourly data validation successful")


# ==========================================
# 4. CREATE TARGET VARIABLE
# ==========================================

events = log.rename(
    columns={"incident_time": "timestamp"}
)

keys = pd.MultiIndex.from_frame(df[KEY])

event_keys = pd.MultiIndex.from_frame(events[KEY])

assert event_keys.isin(keys).all(), "Unmatched incident"

# Identify actual incident timestamps
incident_now = pd.Series(
    keys.isin(event_keys),
    index=df.index
)

# Group incidents by server
by_server = incident_now.groupby(df["server_id"])

future = pd.Series(False, index=df.index)

# Check for incidents in the next 6 hours
for h in range(1, 7):

    future |= by_server.shift(
        -h,
        fill_value=False
    )

print("Target variable created successfully")


# ==========================================
# 5. CREATE ERROR RATE FEATURE
# ==========================================

requests = df["request_count"]

df["error_rate_pct"] = (
    100 * df["error_count"]
    / requests.replace(0, 1)
)

print("Error rate feature created")


# ==========================================
# 6. CREATE CALENDAR FEATURES
# ==========================================

time = df["timestamp"].dt

df["hour"] = time.hour

df["day_of_week"] = time.day_of_week

df["is_weekend"] = (
    time.day_of_week >= 5
).astype(int)

print("Calendar features created")


# ==========================================
# 7. SELECT METRICS
# ==========================================

metrics = [
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "latency_ms",
    "packet_loss_pct",
    "request_count",
    "error_count",
    "restart_count",
    "active_sessions",
    "error_rate_pct"
]

# Calculate history separately for each server
grouped = df.groupby("server_id")[metrics]

parts = [df]


# ==========================================
# 8. CREATE LAG FEATURES
# ==========================================

for h in [1, 3, 6, 24]:

    lag_features = grouped.shift(h)

    lag_features = lag_features.add_suffix(
        f"_lag_{h}h"
    )

    parts.append(lag_features)

print("Lag features created")


# ==========================================
# 9. CREATE ROLLING FEATURES
# ==========================================

for w in [3, 6, 24]:

    # Rolling average
    means = grouped.transform(
        lambda x: x.rolling(w).mean()
    )

    # Rolling standard deviation
    stds = grouped.transform(
        lambda x: x.rolling(w).std()
    )

    parts.append(
        means.add_suffix(f"_mean_{w}h")
    )

    parts.append(
        stds.add_suffix(f"_std_{w}h")
    )

print("Rolling features created")


# ==========================================
# 10. COMBINE ALL FEATURES
# ==========================================

table = pd.concat(parts, axis=1)

table[TARGET] = future.astype(int)

print("\n========== FEATURE SUMMARY ==========")

print("Total columns:", len(table.columns))

print(
    "Total model features:",
    len(table.columns) - len(KEY) - 1
)


# ==========================================
# 11. CHRONOLOGICAL DATA SPLITTING
# ==========================================

# Training: First 54 days
train_end = start + pd.Timedelta(days=54)

# Validation: Next 18 days
valid_end = start + pd.Timedelta(days=72)

# Testing: Final 18 days
end = start + pd.Timedelta(days=90)

splits = {

    "train": (
        start + 24 * hour,
        train_end
    ),

    "validation": (
        train_end,
        valid_end
    ),

    "test": (
        valid_end,
        end
    )
}


# ==========================================
# 12. PREVENT DATA LEAKAGE AND SAVE
# ==========================================

print("\n========== DATA SPLITTING ==========")

for name, (left, right) in splits.items():

    # Exclude rows whose prediction window
    # crosses into the next dataset
    keep = (
        (df["timestamp"] >= left) &
        (df["timestamp"] + 6 * hour < right)
    )

    subset = table.loc[keep].copy()

    # Validate missing values
    assert not subset.isna().any().any(), (
        f"Missing values in {name}"
    )

    # Save dataset
    subset.to_csv(
        DATA / f"{name}.csv",
        index=False,
        float_format="%.8g"
    )

    # Display results
    print(f"\nDataset: {name.upper()}")

    print("Total records:", len(subset))

    print("Total columns:", len(subset.columns))

    print("Failure cases:", subset[TARGET].sum())

    print("Normal cases:", (subset[TARGET] == 0).sum())

    print(
        "Failure percentage:",
        round(subset[TARGET].mean() * 100, 2),
        "%"
    )

    print("Missing values:", subset.isna().sum().sum())

    print("Start date:", subset["timestamp"].min())

    print("End date:", subset["timestamp"].max())


# ==========================================
# 13. COMPLETION
# ==========================================

print("\n========== FILES SAVED ==========")

print(DATA / "train.csv")
print(DATA / "validation.csv")
print(DATA / "test.csv")

print("\nFeature engineering completed successfully!")