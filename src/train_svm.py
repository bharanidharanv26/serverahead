from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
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
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "failure_next_6h"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

train = pd.read_csv(DATA_DIR / "train.csv")

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

features = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

X_train = train[features]
y_train = train[TARGET]

X_val = validation[features]
y_val = validation[TARGET]

print("========== SERVERAHEAD ==========")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# ==========================================
# 3. FEATURE SCALING
# ==========================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.pkl"
)

print("Feature scaling completed")


# ==========================================
# 4. PRINCIPAL COMPONENT ANALYSIS
# ==========================================

print("\n========== PCA ANALYSIS ==========")

pca = PCA(
    n_components=0.95,
    svd_solver="full"
)

X_train_pca = pca.fit_transform(
    X_train_scaled
)

X_val_pca = pca.transform(
    X_val_scaled
)

variance = pca.explained_variance_ratio_.sum()

reduction = (
    1 - X_train_pca.shape[1] / X_train.shape[1]
) * 100

print("Original features:", X_train.shape[1])

print("PCA components:", X_train_pca.shape[1])

print(
    "Variance retained:",
    round(variance * 100, 2),
    "%"
)

print(
    "Dimension reduction:",
    round(reduction, 2),
    "%"
)

joblib.dump(
    pca,
    MODEL_DIR / "pca.pkl"
)


# ==========================================
# 5. PCA EXPLAINED VARIANCE GRAPH
# ==========================================

cumulative_variance = np.cumsum(
    pca.explained_variance_ratio_
)

plt.figure(figsize=(12, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance * 100,
    marker="o",
    markersize=3,
    color="royalblue"
)

plt.axhline(
    y=95,
    color="red",
    linestyle="--",
    label="95% variance"
)

plt.xlabel("Number of Principal Components")

plt.ylabel("Cumulative Explained Variance (%)")

plt.title("ServerAhead - PCA Explained Variance")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pca_explained_variance.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. SAVE PCA COMPONENT WEIGHTS
# ==========================================

component_names = [
    f"PC{i + 1}"
    for i in range(pca.n_components_)
]

loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=component_names
)

loadings.to_csv(
    REPORT_DIR / "pca_component_weights.csv"
)

variance_report = pd.DataFrame({

    "Component": component_names,

    "Explained Variance": (
        pca.explained_variance_ratio_
    ),

    "Cumulative Variance": cumulative_variance
})

variance_report.to_csv(
    REPORT_DIR / "pca_variance.csv",
    index=False
)


# ==========================================
# 7. SVM CONFIGURATIONS
# ==========================================

configs = [

    {"C": 1, "gamma": "scale"},

    {"C": 5, "gamma": "scale"},

    {"C": 10, "gamma": "scale"},

    {"C": 5, "gamma": 0.001}

]

tuning_results = []


# ==========================================
# 8. SVM TRAINING FUNCTION
# ==========================================

def train_svm(name, X_fit, X_valid):

    best_model = None
    best_score = -1
    best_config = None

    start_time = time.perf_counter()

    for i, config in enumerate(configs, 1):

        print(f"\n{name} - Configuration {i}")

        print(config)

        model = SVC(
            kernel="rbf",
            C=config["C"],
            gamma=config["gamma"],
            class_weight="balanced",
            cache_size=512
        )

        model.fit(X_fit, y_train)

        scores = model.decision_function(X_valid)

        ap = average_precision_score(
            y_val,
            scores
        )

        print("Average Precision:", round(ap, 4))

        tuning_results.append({

            "Model": name,

            "C": config["C"],

            "Gamma": config["gamma"],

            "Average Precision": ap
        })

        if ap > best_score:

            best_score = ap
            best_model = model
            best_config = config

    elapsed = time.perf_counter() - start_time

    print("\nBest configuration:", best_config)

    print(
        "Total tuning time:",
        round(elapsed, 2),
        "seconds"
    )

    return best_model, elapsed


# ==========================================
# 9. TRAIN SVM WITHOUT PCA
# ==========================================

print("\n========== SVM WITHOUT PCA ==========")

svm_normal, normal_time = train_svm(
    "SVM Without PCA",
    X_train_scaled,
    X_val_scaled
)


# ==========================================
# 10. TRAIN SVM WITH PCA
# ==========================================

print("\n========== SVM WITH PCA ==========")

svm_pca, pca_time = train_svm(
    "SVM With PCA",
    X_train_pca,
    X_val_pca
)


# ==========================================
# 11. THRESHOLD SELECTION
# ==========================================

def find_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    return float(thresholds[np.argmax(f1)])


# ==========================================
# 12. EVALUATION FUNCTION
# ==========================================

def evaluate(name, model, X_valid):

    scores = model.decision_function(X_valid)

    threshold = find_threshold(
        y_val,
        scores
    )

    predictions = (
        scores >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results = {

        "Model": name,

        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),

        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_val, scores
        ),

        "Average Precision": average_precision_score(
            y_val, scores
        ),

        "True Positives": tp,

        "True Negatives": tn,

        "False Positives": fp,

        "False Negatives": fn,

        "False Alerts Per Server Day": (
            fp / (len(y_val) / 24)
        )
    }

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Failure"]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{name} - Validation Confusion Matrix")

    filename = name.lower().replace(" ", "_")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return results


# ==========================================
# 13. EVALUATE BOTH SVM MODELS
# ==========================================

normal_results = evaluate(
    "SVM Without PCA",
    svm_normal,
    X_val_scaled
)

pca_results = evaluate(
    "SVM With PCA",
    svm_pca,
    X_val_pca
)

svm_results = pd.DataFrame([
    normal_results,
    pca_results
])

print("\n========== SVM COMPARISON ==========")

print(
    svm_results.set_index("Model").T.round(4)
)

svm_results.to_csv(
    REPORT_DIR / "svm_comparison.csv",
    index=False
)

pd.DataFrame(tuning_results).to_csv(
    REPORT_DIR / "svm_tuning.csv",
    index=False
)


# ==========================================
# 14. SAVE MODELS
# ==========================================

joblib.dump(
    svm_normal,
    MODEL_DIR / "svm_without_pca.pkl"
)

joblib.dump(
    svm_pca,
    MODEL_DIR / "svm_with_pca.pkl"
)

svm_thresholds = {

    "SVM Without PCA": normal_results["Threshold"],

    "SVM With PCA": pca_results["Threshold"]
}

joblib.dump(
    svm_thresholds,
    MODEL_DIR / "svm_thresholds.pkl"
)


# ==========================================
# 15. COMPARE ALL FOUR MODELS
# ==========================================

previous_results = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

all_results = pd.concat(
    [previous_results, svm_results],
    ignore_index=True
)

all_results = all_results.sort_values(
    "Average Precision",
    ascending=False
)

print("\n========== ALL MODELS ==========")

print(
    all_results.set_index("Model").T.round(4)
)

all_results.to_csv(
    REPORT_DIR / "all_models_comparison.csv",
    index=False
)


# ==========================================
# 16. MODEL COMPARISON GRAPH
# ==========================================

metrics = [
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Average Precision"
]

all_results.set_index("Model")[metrics].T.plot(
    kind="bar",
    figsize=(14, 7),
    color=[
        "royalblue",
        "orange",
        "seagreen",
        "purple"
    ]
)

plt.title("ServerAhead - All Models Comparison")

plt.ylabel("Validation Score")

plt.ylim(0, 1.1)

plt.xticks(rotation=0)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "all_models_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. FINAL SUMMARY
# ==========================================

print("\n========== PCA SUMMARY ==========")

print("Original features:", X_train.shape[1])

print("Reduced dimensions:", X_train_pca.shape[1])

print("Variance retained:", round(variance * 100, 2), "%")

print("Dimension reduction:", round(reduction, 2), "%")

print(
    "Tuning time without PCA:",
    round(normal_time, 2),
    "seconds"
)

print(
    "Tuning time with PCA:",
    round(pca_time, 2),
    "seconds"
)

print(
    "\nBest validation model:",
    all_results.iloc[0]["Model"]
)

print("\nPhase 7 completed successfully!")
