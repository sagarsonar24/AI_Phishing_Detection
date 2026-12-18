
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

DATA_PATH = Path("data/processed/train_model_ready.csv")
REPORT_DIR = Path("reports/feature_quality")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "label"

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

# Thresholds used to flag potential issues
NEAR_CONSTANT_THRESHOLD = 0.99
HIGH_CORRELATION_THRESHOLD = 0.90


# ==================================================
# LOAD DATA
# ==================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded:", df.shape)

    X = df[FEATURES]

    return df, X


# ==================================================
# FEATURE QUALITY REPORT
# ==================================================

def generate_quality_report(X):

    rows = []

    for feature in FEATURES:

        series = X[feature]

        value_counts = series.value_counts(dropna=False)

        most_common_value = value_counts.index[0]
        most_common_count = value_counts.iloc[0]

        dominant_percentage = (
            most_common_count / len(series)
        ) * 100

        zero_count = (series == 0).sum()

        zero_percentage = (
            zero_count / len(series)
        ) * 100

        rows.append({
            "feature": feature,
            "unique_values": series.nunique(),
            "variance": series.var(),
            "std_dev": series.std(),
            "zero_count": zero_count,
            "zero_percentage": zero_percentage,
            "most_common_value": most_common_value,
            "dominant_percentage": dominant_percentage,
            "is_constant": series.nunique() <= 1,
            "is_near_constant": (
                dominant_percentage >= NEAR_CONSTANT_THRESHOLD * 100
            )
        })

    report = pd.DataFrame(rows)

    report = report.sort_values(
        by="dominant_percentage",
        ascending=False
    )

    report.to_csv(
        REPORT_DIR / "feature_quality_report.csv",
        index=False
    )

    print("\nFEATURE QUALITY REPORT")
    print("=" * 90)

    print(report.to_string(index=False))

    return report


# ==================================================
# CONSTANT FEATURES
# ==================================================

def find_constant_features(report):

    constant_features = report[
        report["is_constant"]
    ]

    print("\nCONSTANT FEATURES")
    print("=" * 60)

    if constant_features.empty:

        print("No constant features found.")

    else:

        print(
            constant_features[
                ["feature", "unique_values", "variance"]
            ].to_string(index=False)
        )

    constant_features.to_csv(
        REPORT_DIR / "constant_features.csv",
        index=False
    )

    return constant_features


# ==================================================
# NEAR-CONSTANT FEATURES
# ==================================================

def find_near_constant_features(report):

    near_constant = report[
        report["is_near_constant"]
        & ~report["is_constant"]
    ]

    print("\nNEAR-CONSTANT FEATURES")
    print("=" * 60)

    if near_constant.empty:

        print("No near-constant features found.")

    else:

        print(
            near_constant[
                [
                    "feature",
                    "unique_values",
                    "dominant_percentage",
                    "zero_percentage"
                ]
            ].to_string(index=False)
        )

    near_constant.to_csv(
        REPORT_DIR / "near_constant_features.csv",
        index=False
    )

    return near_constant


# ==================================================
# ZERO PERCENTAGE ANALYSIS
# ==================================================

def plot_zero_percentage(report):

    print("\nGenerating zero percentage chart...")

    zero_report = report.sort_values(
        "zero_percentage",
        ascending=False
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=zero_report,
        x="zero_percentage",
        y="feature"
    )

    plt.title("Percentage of Zero Values by Feature")
    plt.xlabel("Percentage of Zero Values")
    plt.ylabel("Feature")

    plt.xlim(0, 100)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "zero_percentage.png",
        dpi=200
    )

    plt.close()

    print("Zero percentage chart saved.")


# ==================================================
# CORRELATION ANALYSIS
# ==================================================

def correlation_analysis(X):

    print("\nCORRELATION ANALYSIS")
    print("=" * 60)

    correlation = X.corr()

    correlation.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "correlation_heatmap.png",
        dpi=200
    )

    plt.close()

    # Find highly correlated feature pairs
    upper_triangle = correlation.where(
        np.triu(np.ones(correlation.shape), k=1).astype(bool)
    )

    high_correlations = (
        upper_triangle.stack()
        .reset_index()
    )

    high_correlations.columns = [
        "feature_1",
        "feature_2",
        "correlation"
    ]

    high_correlations["absolute_correlation"] = (
        high_correlations["correlation"].abs()
    )

    high_correlations = high_correlations[
        high_correlations["absolute_correlation"]
        >= HIGH_CORRELATION_THRESHOLD
    ]

    high_correlations = high_correlations.sort_values(
        "absolute_correlation",
        ascending=False
    )

    print("\nHighly correlated pairs (|correlation| >= 0.90):")

    if high_correlations.empty:

        print("No highly correlated feature pairs found.")

    else:

        print(high_correlations.to_string(index=False))

    high_correlations.to_csv(
        REPORT_DIR / "highly_correlated_features.csv",
        index=False
    )

    return correlation, high_correlations


## Step 2 — Add the main execution section
# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 70)
    print("AI PHISHING DETECTION")
    print("FEATURE QUALITY ANALYSIS")
    print("=" * 70)

    df, X = load_data()

    # 1. Generate feature quality report
    report = generate_quality_report(X)

    # 2. Detect constant features
    constant_features = find_constant_features(report)

    # 3. Detect near-constant features
    near_constant_features = find_near_constant_features(report)

    # 4. Analyze zero percentages
    plot_zero_percentage(report)

    # 5. Correlation analysis
    correlation, high_correlations = correlation_analysis(X)

    # 6. Final summary
    print("\n" + "=" * 70)
    print("FEATURE QUALITY ANALYSIS COMPLETED")
    print("=" * 70)

    print("Total features:", len(FEATURES))
    print("Constant features:", len(constant_features))
    print("Near-constant features:", len(near_constant_features))
    print("Highly correlated pairs:", len(high_correlations))

    print("\nReports saved to:")
    print(REPORT_DIR.resolve())


if __name__ == "__main__":
    main()
