# ServerAhead

ServerAhead uses hourly server measurements to flag the risk of an incident in the next **six hours**. A separate forecast estimates CPU usage for the next **24 hours**. The Streamlit dashboard replays synthetic data so a reviewer can compare a warning with what happened next.

**[Project report](reports/ServerAhead_Report.pdf)** · **[Live demo guide](DEMO.md)** · **[Stress results](reports/stress_summary.csv)**

## Run the dashboard

From the project root in Windows PowerShell, use a fresh environment with Python 3.14, the Python series used for development. Keep the saved data, models and reports in place. Load only trusted model files.

```powershell
python -m venv .demoenv
.\.demoenv\Scripts\python.exe -m pip install -r requirements.txt
.\.demoenv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open [localhost:8501](http://localhost:8501). If the project environment is already active, just run `python -m streamlit run dashboard/app.py`.

## How the project works

1. **Generate and clean.** The generator creates hourly readings for 20 servers over 90 days and a separate incident log. Cleaning keeps flags for the 1,670 missing readings. The cleaned file contains 43,200 complete rows.
2. **Explore and build features.** The EDA notebook examines workload patterns and incident history. The feature script uses time of day, past readings, error rates and rolling statistics. Each row has 117 model inputs. The target indicates whether a logged incident occurs in the following six hours on that server.
3. **Train and validate.** The chronological split contains 25,320 training rows, 8,520 validation rows and 8,520 test rows. The first day supplies lag history. The six-hour boundaries prevent labels crossing splits. Validation average precision ranks the models.
4. **Score and forecast.** Gradient Boosting supplies the risk score. The forecast notebook compares exponential smoothing with a seasonal naive forecast. The dashboard reads saved outputs and displays recommendations for human review.

## Rebuild the outputs

Use a separate working copy because the pipeline regenerates files. In an activated environment with the dependencies installed, run these commands from the project root.

```powershell
python src/generate_data.py
python src/clean_data.py
```

Run all cells of [01_eda.ipynb](notebooks/01_eda.ipynb) in the same environment, then run the following scripts in order.

```powershell
python src/feature_engineering.py
python src/train_models.py
python src/train_svm.py
python src/evaluate_model.py
```

Run all cells of [02_forecasting.ipynb](notebooks/02_forecasting.ipynb) before the stress test.

```powershell
python src/stress_test.py
python -m streamlit run dashboard/app.py
```

The stress test checks the baseline against saved predictions and writes `stress_detail.csv`, `stress_summary.csv` and `incident_coverage.csv` under `reports/`.

## Interpreting a warning

| Level | Approximate score | Suggested response |
|---|---|---|
| Low | Below 0.22794 | Continue routine monitoring. |
| Medium | From 0.22794 to below 0.81471 | Review recent changes in latency, errors and resource use. |
| High | At least 0.81471 | Check service health and known workload changes before escalating. |

The saved configuration holds the precise cutoffs. The high cutoff targets validation F1. Including medium alerts raised validation recall to 75%. Scores rank risk and are not calibrated probabilities.

## What the test showed

- Of 207 high-risk server-hours, 123 preceded an incident and 84 did not. Precision was **59.42%** and hourly recall was **61.19%**.
- Among 34 incidents with six complete prior predictions, **31 had at least one high alert**. A single incident may make several hourly labels positive.
- Exponential smoothing had a test mean absolute error of **9.46 CPU percentage points**, compared with **10.79** for seasonal naive.
- The unfamiliar night workload produced 19 high alerts out of 20 profiles. Test with representative workloads before using these thresholds operationally. The stress results cover one snapshot. No live incident prevention was measured.

## Data dictionary

All times use UTC. Each telemetry row represents one server-hour.

| Field | Meaning |
|---|---|
| `server_id` | Server identifier shared across telemetry, incidents and forecasts |
| `timestamp` | Hour of observation or forecast target time |
| `cpu_pct`, `memory_pct`, `disk_pct` | CPU, memory and disk utilisation, each from 0 to 100% |
| `latency_ms` | Latency in milliseconds |
| `packet_loss_pct` | Percentage of packets lost |
| `request_count`, `error_count`, `restart_count` | Requests, errors and restarts in the hour |
| `active_sessions` | Number of active sessions |
| `incident_time`, `incident_type` | Event time and category, covering CPU overload, memory saturation or network delay |
| `*_missing` | Original reading missing (1) or observed (0) for CPU, memory, disk and latency |
| `error_rate_pct` | Errors as a percentage of requests, with a guard for zero requests |
| `hour`, `day_of_week`, `is_weekend` | UTC hour, weekday starting Monday at 0, and weekend flag |
| `*_lag_Nh` | Value 1, 3, 6 or 24 hours earlier on the same server |
| `*_mean_Nh`, `*_std_Nh` | Mean and sample standard deviation over 3, 6 or 24 hours |
| `failure_next_6h` | 1 if an incident occurs after the observation and within six hours, otherwise 0 |
| `risk_score`, `risk_level`, `prediction` | Model score, alert band and binary high-risk flag |
| `recommended_action` | Suggested response for the operator |
| `model`, `horizon`, `forecast_cpu` | Forecast method, hours ahead (1 to 24) and predicted CPU utilisation in percent |
