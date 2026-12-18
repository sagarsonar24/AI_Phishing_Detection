import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/model_evaluation")
OUTPUT_DIR = REPORT_DIR / "hyperparameter_optimization"
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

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

RANDOM_STATE = 42
CV_FOLDS = 4
N_ITER = 30

# ==================================================
# LOAD DATA
# ==================================================

def load_data(split):

    X = pd.read_csv(DATA_DIR / f"X_{split}.csv")
    y = pd.read_csv(DATA_DIR / f"y_{split}.csv").iloc[:, 0]

    X = X[FEATURES]

    print(f"{split.capitalize()} data loaded:")
    print(f"X: {X.shape}")
    print(f"y: {y.shape}")

    return X, y


# ==================================================
# PARAMETER SEARCH SPACE
# ==================================================

PARAMETER_SPACE = {
    "max_depth": [12, 15, 18, 22],
    "min_samples_leaf": [2, 3, 5, 7],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2", 0.7]
}


# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate_model(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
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
        "roc_auc": roc_auc_score(y, probabilities)
    }


# ==================================================
# RANDOMIZED SEARCH
# ==================================================

def perform_search(X_train, y_train):

    print("\n" + "=" * 70)
    print("STARTING RANDOMIZED HYPERPARAMETER SEARCH")
    print("=" * 70)

    base_model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=PARAMETER_SPACE,
        n_iter=N_ITER,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=2,
        return_train_score=True
    )

    search.fit(X_train, y_train)

    print("\nSEARCH COMPLETED")
    print("=" * 70)

    print("Best CV F1 Score:", round(search.best_score_, 4))
    print("\nBest Parameters:")
    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    return search


# ==================================================
# VALIDATION EVALUATION
# ==================================================

def evaluate_best_model(model, X_train, y_train, X_validation, y_validation):

    print("\n" + "=" * 70)
    print("BEST MODEL EVALUATION")
    print("=" * 70)

    train_metrics = evaluate_model(model, X_train, y_train)
    validation_metrics = evaluate_model(
        model, X_validation, y_validation
    )

    results = {
        "train_accuracy": train_metrics["accuracy"],
        "validation_accuracy": validation_metrics["accuracy"],
        "accuracy_gap": (
            train_metrics["accuracy"] -
            validation_metrics["accuracy"]
        ),
        "train_precision": train_metrics["precision"],
        "validation_precision": validation_metrics["precision"],
        "train_recall": train_metrics["recall"],
        "validation_recall": validation_metrics["recall"],
        "train_f1": train_metrics["f1_score"],
        "validation_f1": validation_metrics["f1_score"],
        "f1_gap": (
            train_metrics["f1_score"] -
            validation_metrics["f1_score"]
        ),
        "train_roc_auc": train_metrics["roc_auc"],
        "validation_roc_auc": validation_metrics["roc_auc"]
    }

    print("\nTRAIN METRICS")
    for metric, value in train_metrics.items():
        print(f"{metric:12}: {value:.4f}")

    print("\nVALIDATION METRICS")
    for metric, value in validation_metrics.items():
        print(f"{metric:12}: {value:.4f}")

    print("\nGeneralization Gap")
    print(f"Accuracy Gap: {results['accuracy_gap']:.4f}")
    print(f"F1 Gap      : {results['f1_gap']:.4f}")

    # Confusion matrix
    predictions = model.predict(X_validation)
    cm = confusion_matrix(y_validation, predictions)

    print("\nVALIDATION CONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0
        )
    )

    # Save evaluation results
    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "best_model_metrics.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=["Actual_Class_0", "Actual_Class_1"],
        columns=["Predicted_Class_0", "Predicted_Class_1"]
    ).to_csv(
        OUTPUT_DIR / "best_model_confusion_matrix.csv"
    )

    return results


# ==================================================
# SAVE SEARCH RESULTS
# ==================================================

def save_search_results(search):

    cv_results = pd.DataFrame(search.cv_results_)

    cv_results = cv_results.sort_values(
        "rank_test_score"
    )

    cv_results.to_csv(
        OUTPUT_DIR / "randomized_search_results.csv",
        index=False
    )

    # Compact top 10
    top_results = cv_results[
        [
            "rank_test_score",
            "mean_test_score",
            "std_test_score",
            "mean_train_score",
            "params"
        ]
    ].head(10)

    top_results.to_csv(
        OUTPUT_DIR / "top_10_configurations.csv",
        index=False
    )

    print("\nTOP 10 CONFIGURATIONS")
    print("=" * 70)
    print(top_results.to_string(index=False))


# ==================================================
# SAVE MODEL
# ==================================================

def save_model(model):

    model_path = MODEL_DIR / "random_forest_optimized.pkl"

    joblib.dump(model, model_path)

    print("\nOPTIMIZED MODEL SAVED")
    print("=" * 70)
    print(model_path.resolve())


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("AI-BASED PHISHING WEBSITE DETECTION")
    print("HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)

    # Load data
    X_train, y_train = load_data("train")
    X_validation, y_validation = load_data("validation")

    # Search
    search = perform_search(X_train, y_train)

    # Best model is refitted on full training data by default
    best_model = search.best_estimator_

    # Save search results
    save_search_results(search)

    # Evaluate
    metrics = evaluate_best_model(
        best_model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # Save optimized model separately
    save_model(best_model)

    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION COMPLETED")
    print("=" * 70)

    print("\nValidation F1:", round(metrics["validation_f1"], 4))
    print("Validation Accuracy:", round(metrics["validation_accuracy"], 4))
    print("Validation ROC-AUC:", round(metrics["validation_roc_auc"], 4))

    print("\nReports saved in:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()