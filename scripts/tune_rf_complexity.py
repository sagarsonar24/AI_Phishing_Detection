import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/model_evaluation")
OUTPUT_DIR = REPORT_DIR / "complexity_experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

def load_data(split):

    X = pd.read_csv(DATA_DIR / f"X_{split}.csv")
    y = pd.read_csv(DATA_DIR / f"y_{split}.csv").iloc[:, 0]

    return X[FEATURES], y


# ==================================================
# EXPERIMENT CONFIGURATIONS
# ==================================================

EXPERIMENTS = [
    {
        "name": "RF_Baseline",
        "max_depth": None,
        "min_samples_leaf": 1
    },
    {
        "name": "RF_Depth10",
        "max_depth": 10,
        "min_samples_leaf": 1
    },
    {
        "name": "RF_Depth20",
        "max_depth": 20,
        "min_samples_leaf": 1
    },
    {
        "name": "RF_Depth10_Leaf5",
        "max_depth": 10,
        "min_samples_leaf": 5
    },
    {
        "name": "RF_Depth15_Leaf5",
        "max_depth": 15,
        "min_samples_leaf": 5
    },
    {
        "name": "RF_Depth20_Leaf10",
        "max_depth": 20,
        "min_samples_leaf": 10
    }
]


# ==================================================
# EVALUATION
# ==================================================

def evaluate(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities)
    }


# ==================================================
# RUN EXPERIMENTS
# ==================================================

def run_experiments(X_train, y_train, X_validation, y_validation):

    results = []

    for config in EXPERIMENTS:

        print("\n" + "=" * 65)
        print("Experiment:", config["name"])
        print("=" * 65)

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=config["max_depth"],
            min_samples_split=2,
            min_samples_leaf=config["min_samples_leaf"],
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        train_metrics = evaluate(model, X_train, y_train)
        validation_metrics = evaluate(
            model,
            X_validation,
            y_validation
        )

        accuracy_gap = (
            train_metrics["accuracy"] -
            validation_metrics["accuracy"]
        )

        f1_gap = (
            train_metrics["f1_score"] -
            validation_metrics["f1_score"]
        )

        row = {
            "experiment": config["name"],
            "max_depth": config["max_depth"],
            "min_samples_leaf": config["min_samples_leaf"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_accuracy": validation_metrics["accuracy"],
            "accuracy_gap": accuracy_gap,
            "train_f1": train_metrics["f1_score"],
            "validation_f1": validation_metrics["f1_score"],
            "f1_gap": f1_gap,
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_roc_auc": validation_metrics["roc_auc"]
        }

        results.append(row)

        print(f"Train Accuracy      : {train_metrics['accuracy']:.4f}")
        print(f"Validation Accuracy : {validation_metrics['accuracy']:.4f}")
        print(f"Accuracy Gap       : {accuracy_gap:.4f}")
        print(f"Train F1          : {train_metrics['f1_score']:.4f}")
        print(f"Validation F1     : {validation_metrics['f1_score']:.4f}")
        print(f"Validation ROC-AUC: {validation_metrics['roc_auc']:.4f}")

    return pd.DataFrame(results)


# ==================================================
# PLOT COMPARISON
# ==================================================

def plot_results(results):

    # Accuracy comparison
    plt.figure(figsize=(12, 7))

    x = range(len(results))
    width = 0.35

    plt.bar(
        [i - width / 2 for i in x],
        results["train_accuracy"],
        width,
        label="Training Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in x],
        results["validation_accuracy"],
        width,
        label="Validation Accuracy"
    )

    plt.xticks(x, results["experiment"], rotation=25, ha="right")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.title("Random Forest Complexity Comparison")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "complexity_accuracy_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # F1 comparison
    plt.figure(figsize=(12, 7))

    plt.bar(
        results["experiment"],
        results["validation_f1"]
    )

    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Validation F1 Score")
    plt.ylim(0, 1.05)
    plt.title("Validation F1 - Complexity Experiments")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "complexity_f1_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # Generalization gap
    plt.figure(figsize=(12, 7))

    plt.bar(
        results["experiment"],
        results["accuracy_gap"]
    )

    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Accuracy Gap")
    plt.title("Generalization Gap by Experiment")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "complexity_gap_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("RANDOM FOREST COMPLEXITY EXPERIMENTS")
    print("=" * 70)

    X_train, y_train = load_data("train")
    X_validation, y_validation = load_data("validation")

    print("Training set:", X_train.shape)
    print("Validation set:", X_validation.shape)

    results = run_experiments(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    results = results.sort_values(
        "validation_f1",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENT COMPARISON")
    print("=" * 70)

    print(results.to_string(index=False))

    results.to_csv(
        OUTPUT_DIR / "complexity_experiment_results.csv",
        index=False
    )

    plot_results(results)

    print("\nExperiment completed.")
    print("Results saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()