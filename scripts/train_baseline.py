import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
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
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/model_evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Initial model uses 15 features.
# has_at_symbol is excluded because it is constant (always 0).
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

TARGET = "label"

# ==================================================
# LOAD DATA
# ==================================================

def load_split(split_name):
    X = pd.read_csv(DATA_DIR / f"X_{split_name}.csv")
    y = pd.read_csv(DATA_DIR / f"y_{split_name}.csv")

    # Convert target dataframe to Series
    y = y.iloc[:, 0]

    print(f"\n{split_name.upper()} DATA")
    print("-" * 50)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# ==================================================
# TRAIN MODEL
# ==================================================

def train_model(X_train, y_train):

    print("\nTRAINING RANDOM FOREST")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train[FEATURES], y_train)

    print("Model training completed.")
    print("Number of trees:", model.n_estimators)
    print("Number of features:", len(FEATURES))

    return model


# ==================================================
# EVALUATE MODEL
# ==================================================

def evaluate_model(model, X, y, split_name):

    print(f"\n{split_name.upper()} EVALUATION")
    print("=" * 60)

    X = X[FEATURES]

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)
    roc_auc = roc_auc_score(y, probabilities)

    cm = confusion_matrix(y, predictions)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y,
        predictions,
        target_names=["Class 0", "Class 1"],
        zero_division=0
    ))

    # Save evaluation metrics
    metrics = {
        "model": "Random Forest",
        "split": split_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    }

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(
        REPORT_DIR / f"{split_name}_metrics.csv",
        index=False
    )

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Class 0", "Actual Class 1"],
        columns=["Predicted Class 0", "Predicted Class 1"]
    )

    cm_df.to_csv(REPORT_DIR / f"{split_name}_confusion_matrix.csv")

    return metrics


# ==================================================
# FEATURE IMPORTANCE
# ==================================================

def save_feature_importance(model):

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\nFEATURE IMPORTANCE")
    print("=" * 60)
    print(importance_df.to_string(index=False))

    importance_df.to_csv(
        REPORT_DIR / "baseline_feature_importance.csv",
        index=False
    )


# ==================================================
# SAVE MODEL
# ==================================================

def save_model(model):

    model_path = MODEL_DIR / "random_forest_baseline.pkl"

    joblib.dump(model, model_path)

    print("\nMODEL SAVED")
    print("=" * 60)
    print(model_path.resolve())


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("AI-BASED PHISHING WEBSITE DETECTION")
    print("BASELINE RANDOM FOREST TRAINING")
    print("=" * 70)

    # 1. Load training data
    X_train, y_train = load_split("train")

    # 2. Load validation data
    X_validation, y_validation = load_split("validation")

    # 3. Train model using training data only
    model = train_model(X_train, y_train)

    # 4. Evaluate on training set
    train_metrics = evaluate_model(
        model,
        X_train,
        y_train,
        "train"
    )

    # 5. Evaluate on validation set
    validation_metrics = evaluate_model(
        model,
        X_validation,
        y_validation,
        "validation"
    )

    # 6. Save feature importance
    save_feature_importance(model)

    # 7. Save trained model
    save_model(model)

    # 8. Final summary
    print("\n" + "=" * 70)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 70)

    print("\nTRAINING RESULTS")
    print(f"Accuracy : {train_metrics['accuracy']:.4f}")
    print(f"F1 Score: {train_metrics['f1_score']:.4f}")

    print("\nVALIDATION RESULTS")
    print(f"Accuracy : {validation_metrics['accuracy']:.4f}")
    print(f"Precision: {validation_metrics['precision']:.4f}")
    print(f"Recall   : {validation_metrics['recall']:.4f}")
    print(f"F1 Score: {validation_metrics['f1_score']:.4f}")
    print(f"ROC-AUC : {validation_metrics['roc_auc']:.4f}")

    print("\nReports saved in:")
    print(REPORT_DIR.resolve())

    print("\nBaseline model saved in:")
    print(MODEL_DIR.resolve())


if __name__ == "__main__":
    main()