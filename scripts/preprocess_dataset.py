
import pandas as pd
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv"
}

# Exactly the 16 features used by our model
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
    "has_at_symbol",
    "has_double_slash_redirect",
    "tld_length",
    "query_param_count",
    "path_length"
]

TARGET = "label"

# Features that should only contain 0 or 1
BINARY_FEATURES = [
    "trusted_tld",
    "protocol_exists",
    "is_domain_ip",
    "has_at_symbol",
    "has_double_slash_redirect"
]

# Other numeric features should not be negative
NON_NEGATIVE_FEATURES = [
    feature for feature in FEATURES
    if feature not in BINARY_FEATURES
]


# ==========================================
# PREPROCESSING FUNCTION
# ==========================================

def preprocess_split(split_name, filename):

    print("\n" + "=" * 60)
    print(f"PROCESSING {split_name.upper()} DATASET")
    print("=" * 60)

    input_path = RAW_DIR / filename

    # Load original data
    df = pd.read_csv(input_path)

    print("Original shape:", df.shape)

    # --------------------------------------
    # 1. Validate required columns
    # --------------------------------------

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------
    # 2. Validate labels
    # --------------------------------------

    valid_labels = {0, 1}

    actual_labels = set(df[TARGET].unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Unexpected labels found: {actual_labels}"
        )

    # --------------------------------------
    # 3. Extract X and y
    # --------------------------------------

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # --------------------------------------
    # 4. Check numeric data types
    # --------------------------------------

    for column in FEATURES:

        X[column] = pd.to_numeric(
            X[column],
            errors="raise"
        )

    y = pd.to_numeric(y, errors="raise")

    # --------------------------------------
    # 5. Validate binary features
    # --------------------------------------

    for column in BINARY_FEATURES:

        invalid_values = set(X[column].unique()) - {0, 1}

        if invalid_values:
            raise ValueError(
                f"{column} contains invalid binary values: "
                f"{invalid_values}"
            )

    # --------------------------------------
    # 6. Validate non-negative features
    # --------------------------------------

    for column in NON_NEGATIVE_FEATURES:

        if (X[column] < 0).any():

            raise ValueError(
                f"{column} contains negative values"
            )

    # --------------------------------------
    # 7. Check missing values again
    # --------------------------------------

    if X.isnull().any().any() or y.isnull().any():

        raise ValueError(
            "Missing values found during preprocessing"
        )

    # --------------------------------------
    # 8. Save feature matrix and target
    # --------------------------------------

    X.to_csv(
        OUTPUT_DIR / f"X_{split_name}.csv",
        index=False
    )

    y.to_frame(name=TARGET).to_csv(
        OUTPUT_DIR / f"y_{split_name}.csv",
        index=False
    )

    # --------------------------------------
    # 9. Save combined model-ready dataset
    # --------------------------------------

    model_ready = X.copy()
    model_ready[TARGET] = y.values

    model_ready.to_csv(
        OUTPUT_DIR / f"{split_name}_model_ready.csv",
        index=False
    )

    # --------------------------------------
    # 10. Save URL metadata separately
    # --------------------------------------

    metadata_columns = [
        "url",
        "source",
        "canonical_url",
        "first_seen",
        "last_seen",
        "collected_at"
    ]

    available_metadata = [
        column for column in metadata_columns
        if column in df.columns
    ]

    if available_metadata:

        metadata = df[available_metadata].copy()
        metadata[TARGET] = y.values

        metadata.to_csv(
            OUTPUT_DIR / f"{split_name}_metadata.csv",
            index=False
        )

    # --------------------------------------
    # 11. Display results
    # --------------------------------------

    print("Processed X shape:", X.shape)
    print("Processed y shape:", y.shape)

    print("\nLabel counts:")
    print(y.value_counts().sort_index())

    print("\nFeature columns:")
    print(X.columns.tolist())

    print(f"\nSaved {split_name} files successfully!")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    print("AI PHISHING DETECTION")
    print("DATA PREPROCESSING PIPELINE")

    for split_name, filename in SPLITS.items():

        preprocess_split(
            split_name,
            filename
        )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)

    print("\nOutput directory:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
