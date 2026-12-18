import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/random_forest_baseline.pkl")
REPORT_DIR = Path("reports/model_evaluation")
OUTPUT_DIR = REPORT_DIR / "overfitting_analysis"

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

def load_data(split_name):

    X = pd.read_csv(DATA_DIR / f"X_{split_name}.csv")
    y = pd.read_csv(DATA_DIR / f"y_{split_name}.csv").iloc[:, 0]

    X = X[FEATURES]

    print(f"{split_name.capitalize()} loaded: {X.shape}")

    return X, y


# ==================================================
# BASELINE TRAIN / VALIDATION GAP
# ==================================================

def baseline_gap_analysis(model, X_train, y_train, X_validation, y_validation):

    print("\nBASELINE GENERALIZATION GAP")
    print("=" * 60)

    train_predictions = model.predict(X_train)
    validation_predictions = model.predict(X_validation)

    train_accuracy = accuracy_score(y_train, train_predictions)
    validation_accuracy = accuracy_score(y_validation, validation_predictions)

    train_f1 = f1_score(y_train, train_predictions)
    validation_f1 = f1_score(y_validation, validation_predictions)

    accuracy_gap = train_accuracy - validation_accuracy
    f1_gap = train_f1 - validation_f1

    print(f"Training Accuracy   : {train_accuracy:.4f}")
    print(f"Validation Accuracy : {validation_accuracy:.4f}")
    print(f"Accuracy Gap       : {accuracy_gap:.4f}")

    print(f"\nTraining F1        : {train_f1:.4f}")
    print(f"Validation F1      : {validation_f1:.4f}")
    print(f"F1 Gap            : {f1_gap:.4f}")

    gap_df = pd.DataFrame([{
        "train_accuracy": train_accuracy,
        "validation_accuracy": validation_accuracy,
        "accuracy_gap": accuracy_gap,
        "train_f1": train_f1,
        "validation_f1": validation_f1,
        "f1_gap": f1_gap
    }])

    gap_df.to_csv(
        OUTPUT_DIR / "baseline_generalization_gap.csv",
        index=False
    )

    return gap_df


# ==================================================
# LEARNING CURVE ANALYSIS
# ==================================================

def generate_learning_curve(X_train, y_train):

    print("\nGENERATING LEARNING CURVE")
    print("=" * 60)

    diagnostic_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    train_sizes = np.linspace(0.2, 1.0, 5)

    sizes, train_scores, validation_scores = learning_curve(
        estimator=diagnostic_model,
        X=X_train,
        y=y_train,
        train_sizes=train_sizes,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        shuffle=True,
        random_state=42
    )

    # Calculate means and standard deviations
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    validation_mean = validation_scores.mean(axis=1)
    validation_std = validation_scores.std(axis=1)

    gap = train_mean - validation_mean

    results = pd.DataFrame({
        "training_samples": sizes,
        "training_accuracy_mean": train_mean,
        "training_accuracy_std": train_std,
        "cv_accuracy_mean": validation_mean,
        "cv_accuracy_std": validation_std,
        "generalization_gap": gap
    })

    print("\nLEARNING CURVE RESULTS")
    print("-" * 80)
    print(results.to_string(index=False))

    results.to_csv(
        OUTPUT_DIR / "learning_curve_results.csv",
        index=False
    )

    # --------------------------------------------------
    # PLOT LEARNING CURVE
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        train_mean,
        marker="o",
        linewidth=2,
        label="Training Accuracy"
    )

    plt.plot(
        sizes,
        validation_mean,
        marker="o",
        linewidth=2,
        label="Cross-validation Accuracy"
    )

    # Variability bands
    plt.fill_between(
        sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15
    )

    plt.fill_between(
        sizes,
        validation_mean - validation_std,
        validation_mean + validation_std,
        alpha=0.15
    )

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Accuracy")
    plt.title("Random Forest Learning Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "learning_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nLearning curve plot saved.")

    # --------------------------------------------------
    # PLOT GENERALIZATION GAP
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        gap,
        marker="o",
        linewidth=2
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel("Number of Training Samples")
    plt.ylabel("Training Accuracy - CV Accuracy")
    plt.title("Learning Curve Generalization Gap")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "learning_curve_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Generalization gap plot saved.")

    return results


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("AI PHISHING DETECTION")
    print("OVERFITTING ANALYSIS")
    print("=" * 70)

    # Load baseline model
    print("\nLoading baseline model...")
    baseline_model = joblib.load(MODEL_PATH)
    print("Baseline model loaded.")

    # Load training data
    X_train, y_train = load_data("train")

    # Load validation data
    X_validation, y_validation = load_data("validation")

    # Baseline generalization gap
    baseline_gap_analysis(
        baseline_model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # Learning curve using training data only
    learning_curve_results = generate_learning_curve(
        X_train,
        y_train
    )

    print("\n" + "=" * 70)
    print("OVERFITTING ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    for file in OUTPUT_DIR.iterdir():
        print("-", file.name)

    print("\nSaved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()