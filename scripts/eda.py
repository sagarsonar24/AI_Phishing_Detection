
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/eda")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    df = pd.read_csv(DATA_DIR / "train_model_ready.csv")

    print("Dataset loaded successfully")
    print("Shape:", df.shape)

    return df


# ==========================================
# 1. FEATURE STATISTICS
# ==========================================

def feature_statistics(df):

    print("\nFEATURE STATISTICS")
    print("=" * 60)

    stats = df[FEATURES].describe().T

    print(stats)

    stats.to_csv(REPORT_DIR / "feature_statistics.csv")

    return stats


# ==========================================
# 2. FEATURE DISTRIBUTION
# ==========================================

def feature_distributions(df):

    print("\nGenerating feature distribution plots...")

    for feature in FEATURES:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=feature,
            hue=TARGET,
            bins=30,
            kde=False,
            element="bars"
        )

        plt.title(f"Distribution of {feature} by Class")
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{feature}_distribution.png",
            dpi=150
        )

        plt.close()

    print("Distribution plots saved.")


# ==========================================
# 3. CORRELATION HEATMAP
# ==========================================

def correlation_analysis(df):

    print("\nGenerating correlation heatmap...")

    correlation = df[FEATURES].corr()

    correlation.to_csv(
        REPORT_DIR / "feature_correlation.csv"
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

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "correlation_heatmap.png",
        dpi=200
    )

    plt.close()

    print("Correlation heatmap saved.")


# ==========================================
# 4. COMPARE FEATURE VALUES BY CLASS
# ==========================================

def class_comparison(df):

    print("\nCalculating class-wise feature averages...")

    class_means = df.groupby(TARGET)[FEATURES].mean().T

    class_means.columns = [
        "Class_0_Mean",
        "Class_1_Mean"
    ]

    class_means["Difference"] = (
        class_means["Class_1_Mean"]
        - class_means["Class_0_Mean"]
    )

    class_means["Absolute_Difference"] = (
        class_means["Difference"].abs()
    )

    class_means = class_means.sort_values(
        "Absolute_Difference",
        ascending=False
    )

    print(class_means)

    class_means.to_csv(
        REPORT_DIR / "class_feature_comparison.csv"
    )

    # Plot the 10 features with the largest mean differences
    top_features = class_means.head(10)

    plt.figure(figsize=(12, 7))

    top_features[
        ["Class_0_Mean", "Class_1_Mean"]
    ].plot(kind="bar", figsize=(12, 7))

    plt.title("Top 10 Features: Mean Comparison Between Classes")
    plt.xlabel("Features")
    plt.ylabel("Mean Feature Value")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "class_comparison_top10.png",
        dpi=200
    )

    plt.close()

    print("Class comparison saved.")


# ==========================================
# 5. LABEL DISTRIBUTION
# ==========================================

def label_distribution(df):

    print("\nLabel distribution:")

    counts = df[TARGET].value_counts().sort_index()

    print(counts)

    counts.to_csv(
        REPORT_DIR / "label_distribution.csv"
    )

    plt.figure(figsize=(7, 5))

    counts.plot(kind="bar")

    plt.title("Training Dataset Label Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "label_distribution.png",
        dpi=150
    )

    plt.close()


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("AI PHISHING DETECTION - EDA")
    print("=" * 60)

    df = load_data()

    feature_statistics(df)
    feature_distributions(df)
    correlation_analysis(df)
    class_comparison(df)
    label_distribution(df)

    print("\n" + "=" * 60)
    print("EDA COMPLETED")
    print("=" * 60)

    print("Reports saved to:", REPORT_DIR.resolve())


if __name__ == "__main__":
    main()
