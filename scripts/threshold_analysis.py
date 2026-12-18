import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/random_forest_optimized.pkl")

OUTPUT_DIR = Path("reports/model_evaluation/threshold_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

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
# LOAD DATA
# ==================================================

def load_validation_data():

    X = pd.read_csv(DATA_DIR / "X_validation.csv")
    y = pd.read_csv(DATA_DIR / "y_validation.csv").iloc[:, 0]

    return X[FEATURES], y


# ==================================================
# THRESHOLD ANALYSIS
# ==================================================

def analyze_thresholds(model, X, y):

    probabilities = model.predict_proba(X)[:, 1]

    results = []

    for threshold in THRESHOLDS:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y, predictions),
            "precision": precision_score(
                y, predictions, zero_division=0
            ),
            "recall": recall_score(
                y, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y, probabilities),
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0
        })

    return pd.DataFrame(results)


# ==================================================
# VISUALIZATION
# ==================================================

def plot_thresholds(results):

    plt.figure(figsize=(11, 7))

    plt.plot(
        results["threshold"],
        results["precision"],
        marker="o",
        label="Precision"
    )

    plt.plot(
        results["threshold"],
        results["recall"],
        marker="o",
        label="Recall"
    )

    plt.plot(
        results["threshold"],
        results["f1_score"],
        marker="o",
        label="F1 Score"
    )

    plt.plot(
        results["threshold"],
        results["accuracy"],
        marker="o",
        label="Accuracy"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Model Performance by Decision Threshold")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "threshold_comparison.png",
        dpi=300
    )
    plt.close()


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("AI PHISHING DETECTION")
    print("THRESHOLD ANALYSIS")
    print("=" * 70)

    print("\nLoading optimized model...")
    model = joblib.load(MODEL_PATH)

    X, y = load_validation_data()

    print("Validation samples:", len(X))
    print("Testing thresholds:", THRESHOLDS)

    results = analyze_thresholds(model, X, y)

    results = results.sort_values("threshold")

    print("\nTHRESHOLD RESULTS")
    print("=" * 110)

    print(results.round(4).to_string(index=False))

    # Save results
    results.to_csv(
        OUTPUT_DIR / "threshold_results.csv",
        index=False
    )

    # Best F1 threshold
    best_f1 = results.loc[results["f1_score"].idxmax()]

    # Best recall threshold
    best_recall = results.loc[results["recall"].idxmax()]

    print("\nBEST F1 THRESHOLD")
    print("=" * 70)
    print(best_f1.to_string())

    print("\nBEST RECALL THRESHOLD")
    print("=" * 70)
    print(best_recall.to_string())

    plot_thresholds(results)

    print("\nTHRESHOLD ANALYSIS COMPLETED")
    print("=" * 70)
    print("Saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()