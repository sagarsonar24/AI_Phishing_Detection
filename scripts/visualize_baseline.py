import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_PATH = Path("models/random_forest_baseline.pkl")
DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/model_evaluation")
PLOT_DIR = REPORT_DIR / "visualizations"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "url_length",
    "hyphen_count",
    "digit_count",
    "subdomain_count",
    "trusted_tld",
    "protocol_exists",
    "special_char_count",
    "entropy",
    "path_depth",
    "domain_length",
    "is_domain_ip",
    "has_double_slash_redirect",
    "tld_length",
    "query_param_count",
    "path_length"
]

# ==================================================
# LOAD MODEL
# ==================================================

def load_model():
    print("Loading trained baseline model...")
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
    return model


# ==================================================
# LOAD DATA
# ==================================================

def load_data(split_name):

    X = pd.read_csv(DATA_DIR / f"X_{split_name}.csv")
    y = pd.read_csv(DATA_DIR / f"y_{split_name}.csv").iloc[:, 0]

    X = X[FEATURES]

    print(f"{split_name.capitalize()} data loaded:")
    print("X:", X.shape)
    print("y:", y.shape)

    return X, y


# ==================================================
# GENERATE PREDICTIONS
# ==================================================

def generate_predictions(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return predictions, probabilities


# ==================================================
# 1. CONFUSION MATRIX
# ==================================================

def plot_confusion_matrix(y, predictions):

    cm = confusion_matrix(y, predictions)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Phishing (1)"],
        yticklabels=["Legitimate (0)", "Phishing (1)"]
    )

    plt.title("Baseline Random Forest - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "baseline_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Confusion matrix saved.")


# ==================================================
# 2. ROC CURVE
# ==================================================

def plot_roc_curve(y, probabilities):

    fpr, tpr, thresholds = roc_curve(y, probabilities)
    auc_score = roc_auc_score(y, probabilities)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {auc_score:.4f})",
        linewidth=2
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "baseline_roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"ROC curve saved. AUC = {auc_score:.4f}")


# ==================================================
# 3. PRECISION-RECALL CURVE
# ==================================================

def plot_precision_recall_curve(y, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label="Random Forest"
    )

    plt.axhline(
        y=y.mean(),
        linestyle="--",
        label=f"Baseline Precision = {y.mean():.2f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "baseline_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Precision-Recall curve saved.")


# ==================================================
# 4. FEATURE IMPORTANCE
# ==================================================

def plot_feature_importance(model):

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=True
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"]
    )

    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "baseline_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Feature importance plot saved.")


# ==================================================
# 5. TRAINING VS VALIDATION METRICS
# ==================================================

def calculate_metrics(y, predictions, probabilities):

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities)
    }


def plot_metric_comparison(train_metrics, validation_metrics):

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    train_values = [
        train_metrics[m] for m in metric_names
    ]

    validation_values = [
        validation_metrics[m] for m in metric_names
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        train_values,
        width,
        label="Training"
    )

    plt.bar(
        x + width / 2,
        validation_values,
        width,
        label="Validation"
    )

    plt.xticks(x, metric_names)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Training vs Validation Performance")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "baseline_train_validation_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("Training vs validation comparison saved.")


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("BASELINE RANDOM FOREST VISUALIZATION")
    print("=" * 70)

    # 1. Load model
    model = load_model()

    # 2. Load training data
    X_train, y_train = load_data("train")

    # 3. Load validation data
    X_validation, y_validation = load_data("validation")

    # 4. Generate predictions
    train_predictions, train_probabilities = generate_predictions(
        model, X_train, y_train
    )

    validation_predictions, validation_probabilities = generate_predictions(
        model, X_validation, y_validation
    )

    # 5. Calculate metrics
    train_metrics = calculate_metrics(
        y_train,
        train_predictions,
        train_probabilities
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions,
        validation_probabilities
    )

    # 6. Generate visualizations
    plot_confusion_matrix(
        y_validation,
        validation_predictions
    )

    plot_roc_curve(
        y_validation,
        validation_probabilities
    )

    plot_precision_recall_curve(
        y_validation,
        validation_probabilities
    )

    plot_feature_importance(model)

    plot_metric_comparison(
        train_metrics,
        validation_metrics
    )

    # 7. Save metrics comparison
    metrics_df = pd.DataFrame([
        {"dataset": "Training", **train_metrics},
        {"dataset": "Validation", **validation_metrics}
    ])

    metrics_df.to_csv(
        REPORT_DIR / "baseline_visualization_metrics.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")
    for file in PLOT_DIR.iterdir():
        print("-", file.name)

    print("\nSaved in:")
    print(PLOT_DIR.resolve())


if __name__ == "__main__":
    main()