"""ServerAhead Phase 11. Run with python src/stress_test.py from the project root.

Use the original synthetic data and your own trusted model files. This script
writes only stress-test reports. It never fits or tunes the classifier.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data" / "processed", ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
model = joblib.load(ROOT / "models" / "final_model.pkl")
cfg = joblib.load(ROOT / "models" / "risk_config.pkl")
telemetry = pd.read_csv(DATA / "telemetry_cleaned.csv", parse_dates=["timestamp"])
pred = pd.read_csv(DATA / "predictions.csv", parse_dates=["timestamp"])
incidents = pd.read_csv(DATA / "incidents_cleaned.csv", parse_dates=["incident_time"])
method = pd.read_csv(DATA / "cpu_forecast.csv")["model"].iloc[0]
columns = cfg["features"]
metrics = ["cpu_pct", "memory_pct", "disk_pct", "latency_ms", "packet_loss_pct",
           "request_count", "error_count", "restart_count", "active_sessions", "error_rate_pct"]


def current_features(history):
    """Rebuild the 117 classifier inputs from one server's available history."""
    h = history.tail(25).copy()
    h["error_rate_pct"] = 100 * h.error_count / h.request_count.replace(0, 1)
    row = h.iloc[-1].to_dict()
    stamp = row["timestamp"]
    row.update(hour=stamp.hour, day_of_week=stamp.dayofweek, is_weekend=int(stamp.dayofweek >= 5))
    for col in metrics:
        series = h[col].to_numpy(dtype=float)
        for lag in (1, 3, 6, 24):
            row[f"{col}_lag_{lag}h"] = series[-1-lag]
        for w in (3, 6, 24):
            row[f"{col}_mean_{w}h"] = series[-w:].mean()
            row[f"{col}_std_{w}h"] = series[-w:].std(ddof=1)
    return [float(format(row[c], ".8g")) for c in columns]


def forecast(history):
    cpu = history.cpu_pct.to_numpy(dtype=float)
    if method == "Seasonal Naive":
        return cpu[-24:]
    if method != "Exponential Smoothing":
        raise ValueError(f"Unexpected forecast method {method}")
    fit = ExponentialSmoothing(
        cpu, seasonal="add", seasonal_periods=24, initialization_method="heuristic"
    ).fit(smoothing_level=0.10, smoothing_seasonal=0.15, optimized=False)
    return np.clip(fit.forecast(24), 0, 100)


def scenarios(frame, number):
    # The last 24 hours are used only for forecast verification.
    yield "Baseline", frame
    end = len(frame) - 24
    prior = np.arange(end - 6, end)
    missing = frame.copy()
    for col in ["cpu_pct", "memory_pct", "disk_pct", "latency_ms"]:
        missing.loc[prior, col] = np.nan
        missing.loc[prior, col + "_missing"] = 1
        missing[col] = missing[col].ffill()
    yield "Missing telemetry", missing

    # Two hours before the forecast and four hours during it.
    surge = frame.copy()
    idx = np.arange(end - 2, end + 4)
    for col in ["request_count", "active_sessions"]:
        surge.loc[idx, col] *= 3
    surge.loc[idx, "cpu_pct"] = (surge.loc[idx, "cpu_pct"] + 35).clip(upper=100)
    surge.loc[idx, "latency_ms"] += 100
    surge.loc[idx, "error_count"] = np.rint(surge.loc[idx, "request_count"] * .025).astype(int)
    yield "Traffic surge", surge

    memory = frame.copy()
    memory.loc[prior, "memory_pct"] = np.linspace(memory.loc[end-7, "memory_pct"], 99, 7)[1:]
    yield "Memory saturation", memory

    # An independent night-shift profile, with no labels or claim of actual failure.
    new = frame.copy()
    new["server_id"] = f"Night_{number:02d}"
    rng = np.random.default_rng(2026 + number)
    hour = new.timestamp.dt.hour.to_numpy()
    night = (hour >= 20) | (hour < 5)
    levels = 34 + night * 54 + rng.normal(0, 5, len(new))
    new["cpu_pct"] = np.clip(levels, 0, 100)
    new["memory_pct"] = np.clip(23 + .68 * levels + rng.normal(0, 4, len(new)), 0, 100)
    new["disk_pct"] = np.linspace(42, 62, len(new))
    new["latency_ms"] = np.maximum(1, 16 + levels + rng.normal(0, 4, len(new)))
    new["packet_loss_pct"] = new.latency_ms * .005
    new["request_count"] = rng.poisson(350 + 65 * new.cpu_pct)
    new["error_count"] = rng.binomial(new.request_count, .004)
    new["active_sessions"] = rng.poisson(20 + .1 * new.request_count)
    new["restart_count"] = 0
    for col in new.filter(like="_missing").columns:
        new[col] = 0
    yield "Unseen night workload", new


def main():
    inputs, rows = [], []
    for number, (_, group) in enumerate(telemetry.groupby("server_id"), 1):
        frame = group.sort_values("timestamp").reset_index(drop=True)
        if len(frame) != 2160 or not frame.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all():
            raise ValueError("Expected 90 days of hourly telemetry for each server.")
        for scenario, data in scenarios(frame, number):
            hist, future = data.iloc[:-24], data.iloc[-24:]
            inputs.append(current_features(hist))
            obs = future.cpu_pct_missing.to_numpy() == 0
            err = (forecast(hist) - future.cpu_pct.to_numpy())[obs]
            rows.append(dict(scenario=scenario, server_id=hist.server_id.iloc[-1],
                             snapshot=hist.timestamp.iloc[-1], observations=len(err),
                             abs_sum=np.abs(err).sum(), squared_sum=(err ** 2).sum()))

    X = pd.DataFrame(inputs, columns=columns)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Unexpected missing or infinite model input.")
    out = pd.DataFrame(rows)
    values = (model.predict_proba(X)[:, 1] if cfg["score_method"] == "predict_proba"
              else model.decision_function(X))
    out["score"] = values
    out["risk"] = np.select([values >= cfg["high_threshold"], values >= cfg["medium_threshold"]],
                            ["High", "Medium"], default="Low")
    baseline = out[out.scenario == "Baseline"].merge(
        pred, left_on=["server_id", "snapshot"], right_on=["server_id", "timestamp"],
        validate="one_to_one"
    )
    if len(baseline) != telemetry.server_id.nunique() or not np.allclose(baseline.score, baseline.risk_score, atol=1e-6):
        raise ValueError("Baseline differs from Phase 8. Check the saved model, inputs and features.")

    summary = out.groupby("scenario", sort=False).agg(
        servers=("risk", "size"), high=("risk", lambda x: (x == "High").sum()),
        medium=("risk", lambda x: (x == "Medium").sum()), low=("risk", lambda x: (x == "Low").sum()),
        n=("observations", "sum"), SAE=("abs_sum", "sum"), SSE=("squared_sum", "sum")
    )
    summary["MAE_pp"] = summary.pop("SAE") / summary.n
    summary["RMSE_pp"] = np.sqrt(summary.pop("SSE") / summary.n)
    out["MAE_pp"] = out.pop("abs_sum") / out.observations
    out["RMSE_pp"] = np.sqrt(out.pop("squared_sum") / out.observations)
    out.to_csv(REPORTS / "stress_detail.csv", index=False)
    summary.to_csv(REPORTS / "stress_summary.csv")
    print("Synthetic stress scenarios at", out.snapshot.iloc[0], "|", method)
    print(summary.round(3).to_string())
    print("Risk counts are responses to simulated conditions, not confirmed failures.")
    print("CPU errors cover the following 24 hours and exclude imputed actuals.")

    # Count each incident once when it has a complete six-hour warning window.
    events = []
    for event in incidents.itertuples():
        hrs = (event.incident_time - pred.timestamp) / pd.Timedelta(hours=1)
        mask = (pred.server_id == event.server_id) & (hrs > 0) & (hrs <= 6)
        if mask.sum() != 6:
            continue
        warned = hrs[mask & pred.risk_level.eq("High")]
        events.append(dict(server_id=event.server_id, incident_time=event.incident_time,
                           incident_type=event.incident_type, detected=not warned.empty,
                           first_warning_hours=warned.max()))
    detail = pd.DataFrame(events)
    if not detail.empty:
        detail.to_csv(REPORTS / "incident_coverage.csv", index=False)
        print(f"Incidents with an advance high alert: {detail.detected.sum()} of {len(detail)}")
    print("Reports saved to", REPORTS)


if __name__ == "__main__":
    main()
