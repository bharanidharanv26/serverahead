from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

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

from sklearn.utils.class_weight import compute_sample_weight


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

EXCLUDE = [
    "server_id",
    "timestamp",
    TARGET
]


# ==========================================
# 2. LOAD DATASETS
# ==========================================

train = pd.read_csv(DATA_DIR / "train.csv")

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

print("========== SERVERAHEAD ==========")
print("Training shape:", train.shape)
print("Validation shape:", validation.shape)


# ==========================================
# 3. SEPARATE INPUT AND OUTPUT
# ==========================================

X_train = train.drop(columns=EXCLUDE)

y_train = train[TARGET]

X_val = validation[X_train.columns]

y_val = validation[TARGET]

print("\nTotal features:", X_train.shape[1])

print("\nTraining class distribution:")
print(y_train.value_counts())

assert X_train.shape[1] == 117
assert not X_train.isna().any().any()
assert not X_val.isna().any().any()


# ==========================================
# 4. HANDLE CLASS IMBALANCE
# ==========================================

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

print("\nClass weights calculated successfully")


# ==========================================
# 5. RANDOM FOREST CONFIGURATIONS
# ==========================================

rf_configs = [

    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 5
    },

    {
        "n_estimators": 150,
        "max_depth": 15,
        "min_samples_leaf": 3
    },

    {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 2
    }

]


# ==========================================
# 6. GRADIENT BOOSTING CONFIGURATIONS
# ==========================================

gb_configs = [

    {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "max_depth": 2
    },

    {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3
    },

    {
        "n_estimators": 150,
        "learning_rate": 0.05,
        "max_depth": 3
    }

]


# ==========================================
# 7. TRAIN AND TUNE RANDOM FOREST
# ==========================================

print("\n========== RANDOM FOREST ==========")

best_rf = None
best_rf_score = -1

tuning_results = []

for i, config in enumerate(rf_configs, 1):

    print(f"\nTraining configuration {i}...")

    model = RandomForestClassifier(
        **config,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    score = average_precision_score(
        y_val,
        probabilities
    )

    print("Average Precision:", round(score, 4))

    tuning_results.append({
        "Model": "Random Forest",
        "Configuration": str(config),
        "Average Precision": score
    })

    if score > best_rf_score:

        best_rf_score = score
        best_rf = model


# ==========================================
# 8. TRAIN AND TUNE GRADIENT BOOSTING
# ==========================================

print("\n========== GRADIENT BOOSTING ==========")

best_gb = None
best_gb_score = -1

for i, config in enumerate(gb_configs, 1):

    print(f"\nTraining configuration {i}...")

    model = GradientBoostingClassifier(
        **config,
        max_features="sqrt",
        random_state=42
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )

    probabilities = model.predict_proba(X_val)[:, 1]

    score = average_precision_score(
        y_val,
        probabilities
    )

    print("Average Precision:", round(score, 4))

    tuning_results.append({
        "Model": "Gradient Boosting",
        "Configuration": str(config),
        "Average Precision": score
    })

    if score > best_gb_score:

        best_gb_score = score
        best_gb = model


# ==========================================
# 9. FIND BEST VALIDATION THRESHOLD
# ==========================================

def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


# ==========================================
# 10. MODEL EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, model):

    probabilities = model.predict_proba(X_val)[:, 1]

    threshold = find_best_threshold(
        y_val,
        probabilities
    )

    predictions = (
        probabilities >= threshold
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
            y_val, probabilities
        ),

        "Average Precision": average_precision_score(
            y_val, probabilities
        ),

        "True Positives": tp,

        "True Negatives": tn,

        "False Positives": fp,

        "False Negatives": fn,

        "False Alerts Per Server Day": (
            fp / (len(y_val) / 24)
        )
    }

    # Save confusion matrix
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
# 11. COMPARE THE MODELS
# ==========================================

rf_results = evaluate_model(
    "Random Forest",
    best_rf
)

gb_results = evaluate_model(
    "Gradient Boosting",
    best_gb
)

results_df = pd.DataFrame([
    rf_results,
    gb_results
])

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.set_index("Model").T.round(4)
)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

pd.DataFrame(tuning_results).to_csv(
    REPORT_DIR / "hyperparameter_results.csv",
    index=False
)


# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({

    "Feature": X_train.columns,

    "Importance": best_rf.feature_importances_

}).sort_values(
    "Importance",
    ascending=False
)

print("\n========== TOP 15 FEATURES ==========")

print(importance.head(15).to_string(index=False))

importance.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)


# ==========================================
# 13. FEATURE IMPORTANCE GRAPH
# ==========================================

top_features = importance.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="royalblue"
)

plt.title("ServerAhead - Top 15 Important Features")

plt.xlabel("Feature Importance")

plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_importance.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. MODEL COMPARISON GRAPH
# ==========================================

comparison = results_df.set_index("Model")[
    [
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Average Precision"
    ]
]

comparison.T.plot(
    kind="bar",
    figsize=(12, 6),
    color=["royalblue", "orange"]
)

plt.title("ServerAhead - Model Comparison")

plt.ylabel("Score")

plt.ylim(0, 1.1)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. SAVE TRAINED MODELS
# ==========================================

joblib.dump(
    best_rf,
    MODEL_DIR / "random_forest.pkl"
)

joblib.dump(
    best_gb,
    MODEL_DIR / "gradient_boosting.pkl"
)

joblib.dump(
    list(X_train.columns),
    MODEL_DIR / "feature_columns.pkl"
)

thresholds = {

    "Random Forest": rf_results["Threshold"],

    "Gradient Boosting": gb_results["Threshold"]
}

joblib.dump(
    thresholds,
    MODEL_DIR / "thresholds.pkl"
)


# ==========================================
# 16. SELECT CURRENT BEST MODEL
# ==========================================

best_model_name = results_df.loc[
    results_df["Average Precision"].idxmax(),
    "Model"
]

print("\n========== BEST MODEL ==========")

print("Best validation model:", best_model_name)

print("\nModels saved successfully!")

print("Phase 6 completed successfully!")