from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

NUM_SERVERS = 20
NUM_DAYS = 90
HOURS = NUM_DAYS * 24

# Reproducible random data
rng = np.random.default_rng(42)

# Output directory
output = Path(__file__).resolve().parents[1] / "data" / "raw"
output.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. GENERATE TIMESTAMPS
# ==========================================

timestamps = pd.date_range(
    start="2026-01-01",
    periods=HOURS,
    freq="h",
    tz="UTC"
)

hour = timestamps.hour.to_numpy()
day = timestamps.day_of_week.to_numpy()


# ==========================================
# 3. SIMULATE WORKLOAD PATTERNS
# ==========================================

# Higher workload during daytime
daily_load = 15 * np.sin(2 * np.pi * (hour - 8) / 24)

# Higher workload on weekdays
weekly_load = np.where(day < 5, 10, -5)

servers = []
incidents = []


# ==========================================
# 4. GENERATE SERVER TELEMETRY
# ==========================================

for i in range(1, NUM_SERVERS + 1):

    server_id = f"Server_{i:02d}"

    # Different workload for each server
    load = 45 + daily_load + weekly_load + rng.uniform(-10, 10)

    # CPU utilisation
    cpu = np.clip(
        load + rng.normal(0, 7, HOURS),
        0, 100
    )

    # Memory utilisation
    memory = 30 + 0.5 * cpu + rng.normal(0, 5, HOURS)

    # Disk utilisation
    disk = rng.uniform(30, 70) + np.linspace(0, 10, HOURS)
    disk += rng.normal(0, 1, HOURS)

    # Network latency
    latency = 20 + 0.8 * cpu + rng.normal(0, 8, HOURS)

    # Server restarts
    restarts = rng.poisson(0.005, HOURS)


    # ==========================================
    # 5. SIMULATE SERVER INCIDENTS
    # ==========================================

    for start in np.flatnonzero(
        rng.random(HOURS - 10) < 0.005
    ):

        # Stress duration between 3 and 10 hours
        duration = rng.integers(3, 11)

        end = start + duration

        window = slice(start, end)

        # Gradually increase resource stress
        ramp = np.linspace(0.2, 1, duration)

        # Select incident type
        kind = rng.choice([
            "CPU overload",
            "Memory saturation",
            "Network delay"
        ])

        if kind == "CPU overload":

            cpu[window] += ramp * rng.uniform(30, 60)
            latency[window] += ramp * 65

        elif kind == "Memory saturation":

            memory[window] += ramp * rng.uniform(30, 55)

        else:

            latency[window] += ramp * rng.uniform(70, 220)

        # 60% of stress events result in incidents
        if rng.random() < 0.6:

            incidents.append([
                timestamps[end],
                server_id,
                kind
            ])

            restarts[end] += 1


    # ==========================================
    # 6. VALIDATE RESOURCE LIMITS
    # ==========================================

    cpu = np.clip(cpu, 0, 100)

    memory = np.clip(memory, 0, 100)

    latency = np.maximum(latency, 1)


    # ==========================================
    # 7. GENERATE APPLICATION METRICS
    # ==========================================

    # Packet loss
    loss = 0.005 * latency + rng.normal(0, 0.15, HOURS)

    # Request count
    requests = rng.poisson(
        500 + 50 * cpu
    )

    # Application error rate
    error_rate = (
        0.001
        + 0.00005 * cpu
        + 0.0001 * np.maximum(latency - 100, 0)
    )

    # Error count
    errors = rng.binomial(
        requests,
        np.clip(error_rate, 0, 1)
    )

    # Active sessions
    sessions = rng.poisson(
        20 + 0.1 * requests
    )


    # ==========================================
    # 8. CREATE SERVER DATAFRAME
    # ==========================================

    servers.append(pd.DataFrame({

        "server_id": server_id,

        "timestamp": timestamps,

        "cpu_pct": cpu.round(2),

        "memory_pct": memory.round(2),

        "disk_pct": np.clip(disk, 0, 100).round(2),

        "latency_ms": latency.round(2),

        "packet_loss_pct": np.clip(loss, 0, 100).round(3),

        "request_count": requests,

        "error_count": errors,

        "restart_count": restarts,

        "active_sessions": sessions

    }))


# ==========================================
# 9. COMBINE ALL SERVER DATA
# ==========================================

df = pd.concat(servers, ignore_index=True)


# ==========================================
# 10. CREATE INCIDENT LOG
# ==========================================

log = pd.DataFrame(
    incidents,
    columns=[
        "incident_time",
        "server_id",
        "incident_type"
    ]
).sort_values("incident_time")


# ==========================================
# 11. SIMULATE MISSING VALUES
# ==========================================

# Approximately 1% missing readings per selected column

for col in [
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "latency_ms"
]:

    df.loc[
        rng.random(len(df)) < 0.01,
        col
    ] = np.nan


# ==========================================
# 12. DATA VALIDATION
# ==========================================

assert df.shape == (NUM_SERVERS * HOURS, 11)

assert not df.duplicated(
    ["server_id", "timestamp"]
).any()

assert (
    df["error_count"] <= df["request_count"]
).all()


# ==========================================
# 13. SAVE DATASETS
# ==========================================

df.to_csv(
    output / "telemetry.csv",
    index=False
)

log.to_csv(
    output / "incidents.csv",
    index=False
)


# ==========================================
# 14. DISPLAY RESULTS
# ==========================================

print("\n========== SERVERAHEAD ==========")

print("\nTotal servers:", df["server_id"].nunique())

print("Total records:", len(df))

print("Total columns:", len(df.columns))

print("Total incidents:", len(log))

print("Missing readings:", df.isna().sum().sum())

print("\n========== TELEMETRY SAMPLE ==========")

print(df.head().to_string())

print("\n========== INCIDENT SAMPLE ==========")

print(log.head().to_string())

print("\n========== INCIDENT DISTRIBUTION ==========")

print(log["incident_type"].value_counts())

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\n========== FILES SAVED ==========")

print(output / "telemetry.csv")

print(output / "incidents.csv")

print("\nDataset generated successfully!")