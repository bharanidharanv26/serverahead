# ServerAhead live demonstration

**Target time: 8 minutes 30 seconds.** Start the dashboard before presenting. Keep the stress summary and report open in separate tabs. Use the saved synthetic example so no live server connection is necessary.

## 0:00 to 0:45 | Introduce the problem

“Imagine looking after 20 servers. CPU usage is rising on several of them. Which one should you check first? ServerAhead uses the last day of readings to flag six-hour incident risk. It also forecasts tomorrow’s CPU usage so the team can plan capacity.”

## 0:45 to 2:15 | Show one warning

Open **Overview**, choose **Server 08** and **Highest risk**. Read the timestamp and risk level aloud. Point to the recent latency and memory readings. Explain that these are clues and cannot prove a root cause.

Ask the audience what they would check first. Use **Reveal next 6 hours**. Read the actual outcome and its time from the screen. Explain that choosing a peak score illustrates the workflow. The full test set measures performance.

## 2:15 to 3:15 | Compare the fleet

Open **All servers**. Compare two servers at the same timestamp. Explain what you would do first with a high alert. Check latency, errors, resource use and any scheduled batch work. Confirm an impact before escalating. Switch to **Latest available** to show the difference between a historical peak and the last scored hour.

## 3:15 to 4:15 | Explain the forecast

Open **CPU forecast** and point out the next 24 hours. Read one peak from the chart. The forecast starts after the last telemetry reading and has its own timeline. The forecast uses CPU history, while the classifier combines several measurements. Exponential smoothing missed by 9.46 percentage points on average, compared with 10.79 for repeating yesterday’s pattern.

## 4:15 to 6:15 | Explain the results

Open **Model results**. Describe the sequence of training, validation and testing. Gradient Boosting ranked first on validation average precision. Random Forest had the better validation F1. Explain that the ranking metric was chosen to compare models across thresholds.

“Out of 207 high-risk hours, 123 were followed by an incident within six hours. We also missed 78 positive hours. When I counted each eligible incident once, 31 out of 34 had at least one advance high alert. One warning can cover an incident even when the other five hours are missed.”

## 6:15 to 7:45 | Show the stress test

Open the last page of the report. Traffic surges produced 20 high alerts and the largest CPU error. Memory pressure produced 16 high alerts without changing the CPU forecast. The most important limitation is the night workload. Nineteen of 20 unfamiliar profiles triggered a high alert even though the test did not inject failures. A scheduled night batch could therefore lead to unnecessary investigation.

## 7:45 to 8:30 | Close

“ServerAhead helps an operator decide which server deserves attention first. It also shows where the model struggles. Before using it on a real system, I would test on more workload patterns, check alert volume with operators and validate the thresholds on new data.”

## Quick viva answers

**Why is 98.10% accuracy insufficient?** Only 201 of 8,520 test hours were positive. Predicting no incidents every time would already score 97.64% accuracy and miss all positive hours.

**Does 91.18% mean accuracy?** It measures the share of eligible incidents with at least one earlier high alert. Hourly recall is 61.19%.

**Why use chronological splits?** The model must predict later events from information available at the time. The split also leaves room for the six-hour target.

**Why use PCA?** It compresses correlated inputs into fewer components. For this SVM, validation average precision dropped from 0.3499 to 0.3305 with PCA.

**Is it live?** The dashboard replays saved synthetic readings and recommendations. It does not automatically change any server.
