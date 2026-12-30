from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "failure_next_6h"


# ==========================================
# 2. LOAD MODEL COMPARISON RESULTS
# ==========================================

results = pd.read_csv(
    REPORT_DIR / "all_models_comparison.csv"
)

results = results.sort_values(
    "Average Precision",
    ascending=False
)

print("========== SERVERAHEAD ==========")

print("\nModel Rankings:")

print(
    results[
        [
            "Model",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ]
    ].to_string(index=False)
)

best_name = results.iloc[0]["Model"]

print("\nSelected Model:", best_name)


# ==========================================
# 3. LOAD SELECTED MODEL
# ==========================================

model_files = {
    "Random Forest": "random_forest.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "SVM Without PCA": "svm_without_pca.pkl",
    "SVM With PCA": "svm_with_pca.pkl"
}

classifier = joblib.load(
    MODEL_DIR / model_files[best_name]
)

features = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

# Include preprocessing for SVM models

steps = []

if best_name.startswith("SVM"):

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    steps.append(("scaler", scaler))

    if best_name == "SVM With PCA":

        pca = joblib.load(
            MODEL_DIR / "pca.pkl"
        )

        steps.append(("pca", pca))

steps.append(("classifier", classifier))

model = Pipeline(steps)


# ==========================================
# 4. RISK SCORE FUNCTION
# ==========================================

def get_scores(X):

    if best_name.startswith("SVM"):
        return model.decision_function(X)

    return model.predict_proba(X)[:, 1]


# ==========================================
# 5. LOAD VALIDATION DATA
# ==========================================

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

X_val = validation[features]

y_val = validation[TARGET]

val_scores = get_scores(X_val)


# ==========================================
# 6. DETERMINE RISK THRESHOLDS
# ==========================================

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_scores
)

# Calculate F1 scores for different thresholds

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

# Select high-risk threshold using maximum F1 score

best_index = np.argmax(f1_values)

high_threshold = float(
    thresholds[best_index]
)

# Select medium-risk threshold targeting
# at least 75% validation recall

medium_candidates = (
    (recall[:-1] >= 0.75) &
    (thresholds < high_threshold)
)

if medium_candidates.any():

    medium_threshold = float(
        thresholds[medium_candidates].max()
    )

else:

    raise ValueError(
        "Cannot establish distinct risk thresholds. "
        "Review validation scores."
    )

print("\n========== RISK THRESHOLDS ==========")

print(
    "Medium threshold:",
    round(medium_threshold, 5)
)

print(
    "High threshold:",
    round(high_threshold, 5)
)

print(
    "Medium-or-higher validation recall:",
    round(
        recall_score(
            y_val,
            val_scores >= medium_threshold
        ),
        4
    )
)


# ==========================================
# 7. SAVE FINAL MODEL AND THRESHOLDS
# ==========================================

joblib.dump(
    model,
    MODEL_DIR / "final_model.pkl"
)

risk_config = {

    "model_name": best_name,

    "medium_threshold": medium_threshold,

    "high_threshold": high_threshold,

    "features": features,

    "score_method": (
        "decision_function"
        if best_name.startswith("SVM")
        else "predict_proba"
    )
}

joblib.dump(
    risk_config,
    MODEL_DIR / "risk_config.pkl"
)

print("\nFinal model and thresholds saved")


# ==========================================
# 8. LOAD UNSEEN TEST DATA
# ==========================================

test = pd.read_csv(
    DATA_DIR / "test.csv",
    parse_dates=["timestamp"]
)

X_test = test[features]

y_test = test[TARGET]

test_scores = get_scores(X_test)

predictions = (
    test_scores >= high_threshold
).astype(int)

print("\n========== TEST DATA ==========")

print("Total records:", len(test))

print("Actual positive cases:", y_test.sum())


# ==========================================
# 9. FINAL MODEL EVALUATION
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

test_precision, test_recall, _ = (
    precision_recall_curve(
        y_test,
        test_scores
    )
)

metrics = {

    "Model": best_name,

    "Accuracy": accuracy_score(
        y_test,
        predictions
    ),

    "Precision": precision_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "Recall": recall_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "F1 Score": f1_score(
        y_test,
        predictions,
        zero_division=0
    ),

    "ROC-AUC": roc_auc_score(
        y_test,
        test_scores
    ),

    "PR-AUC": auc(
        test_recall,
        test_precision
    ),

    "Average Precision": average_precision_score(
        y_test,
        test_scores
    ),

    "True Positives": int(tp),

    "True Negatives": int(tn),

    "False Positives": int(fp),

    "False Negatives": int(fn),

    "False Alerts Per Server Day": (
        fp / (len(test) / 24)
    )
}

print("\n========== FINAL TEST RESULTS ==========")

for key, value in metrics.items():

    if isinstance(value, (float, np.floating)):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

pd.DataFrame([metrics]).to_csv(
    REPORT_DIR / "final_test_results.csv",
    index=False
)


# ==========================================
# 10. RISK CLASSIFICATION
# ==========================================

# Calculate risk levels separately to avoid
# Pandas DataFrame fragmentation warnings.

risk_levels = np.select(

    [
        test_scores >= high_threshold,
        test_scores >= medium_threshold
    ],

    [
        "High",
        "Medium"
    ],

    default="Low"
)

print("\n========== RISK DISTRIBUTION ==========")

print(
    pd.Series(
        risk_levels,
        name="risk_level"
    ).value_counts()
)


# ==========================================
# 11. RECOMMENDED ACTIONS
# ==========================================

actions = {

    "High": "Investigate immediately",

    "Medium": "Increase monitoring and review logs",

    "Low": "Continue routine monitoring"
}

# Create all risk-related columns together

risk_data = pd.DataFrame(

    {
        "risk_score": test_scores,

        "risk_level": risk_levels,

        "prediction": predictions,

        "recommended_action": [
            actions[level] for level in risk_levels
        ]
    },

    index=test.index
)


# ==========================================
# 12. SAVE PREDICTIONS
# ==========================================

display_columns = [

    "server_id",
    "timestamp",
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

# Combine required columns in one operation
# to prevent DataFrame fragmentation.

report = pd.concat(

    [
        test[display_columns],
        risk_data,
        test[[TARGET]]
    ],

    axis=1
)

report.to_csv(
    DATA_DIR / "predictions.csv",
    index=False
)


# ==========================================
# 13. SERVER-WISE RISK SUMMARY
# ==========================================

server_summary = report.groupby(
    "server_id"
).agg(

    average_cpu=("cpu_pct", "mean"),

    average_memory=("memory_pct", "mean"),

    average_latency=("latency_ms", "mean"),

    average_risk_score=("risk_score", "mean"),

    high_risk_hours=(
        "risk_level",
        lambda x: (x == "High").sum()
    ),

    medium_risk_hours=(
        "risk_level",
        lambda x: (x == "Medium").sum()
    ),

    low_risk_hours=(
        "risk_level",
        lambda x: (x == "Low").sum()
    )

).reset_index()

server_summary = server_summary.sort_values(
    "high_risk_hours",
    ascending=False
)

server_summary.to_csv(
    REPORT_DIR / "server_risk_summary.csv",
    index=False
)

print("\n========== TOP 5 SERVERS BY HIGH-RISK HOURS ==========")

print(
    server_summary.head().round(3).to_string(index=False)
)


# ==========================================
# 14. FINAL CONFUSION MATRIX
# ==========================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Failure"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(f"{best_name} - Final Test Results")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. ROC CURVE
# ==========================================

fpr, tpr, _ = roc_curve(
    y_test,
    test_scores
)

plt.figure(figsize=(9, 6))

plt.plot(
    fpr,
    tpr,
    color="royalblue",
    linewidth=2,
    label=f"ROC-AUC = {metrics['ROC-AUC']:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="grey"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ServerAhead - ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "roc_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. PRECISION-RECALL CURVE
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    test_recall,
    test_precision,
    color="seagreen",
    linewidth=2,
    label=f"AP = {metrics['Average Precision']:.3f}"
)

plt.axhline(
    y=y_test.mean(),
    color="red",
    linestyle="--",
    label="Positive class baseline"
)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("ServerAhead - Precision Recall Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. RISK DISTRIBUTION GRAPH
# ==========================================

risk_counts = (
    report["risk_level"]
    .value_counts()
    .reindex(
        ["Low", "Medium", "High"],
        fill_value=0
    )
)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    risk_counts.index,
    risk_counts.values,
    color=["seagreen", "orange", "crimson"]
)

plt.bar_label(bars)

plt.title("ServerAhead - Risk Distribution")

plt.xlabel("Risk Level")

plt.ylabel("Server-Hour Records")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "risk_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 18. COMPLETION
# ==========================================

print("\n========== FILES SAVED ==========")

print("Final model saved")

print("Risk configuration saved")

print("Test predictions saved")

print("Server risk summary saved")

print("Evaluation graphs saved")

print("\nPhase 8 completed successfully!")