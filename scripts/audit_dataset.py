
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

SPLITS = ["train", "validation", "test"]

def audit_dataset():

    datasets = {}

    print("=" * 60)
    print("DATA QUALITY AUDIT")
    print("=" * 60)

    # Load all splits
    for split in SPLITS:
        file_path = DATA_DIR / f"{split}.csv"

        df = pd.read_csv(file_path, low_memory=False)
        datasets[split] = df

        print(f"\n{'=' * 40}")
        print(f"{split.upper()} DATASET")
        print(f"{'=' * 40}")

        # Missing values
        print("\nMissing values:")
        print(df.isnull().sum())

        # Exact duplicates
        print("\nExact duplicate rows:")
        print(df.duplicated().sum())

        # Duplicate URLs
        if "url" in df.columns:
            print("\nDuplicate URLs:")
            print(df["url"].duplicated().sum())

        # Duplicate canonical URLs
        if "canonical_url" in df.columns:
            print("\nDuplicate canonical URLs:")
            print(df["canonical_url"].duplicated().sum())

        # Label distribution
        print("\nLabel distribution:")
        print(df["label"].value_counts().sort_index())

    # Check overlap between splits using canonical URL
    print("\n" + "=" * 60)
    print("CROSS-SPLIT DUPLICATE CHECK")
    print("=" * 60)

    for i in range(len(SPLITS)):
        for j in range(i + 1, len(SPLITS)):

            split_a = SPLITS[i]
            split_b = SPLITS[j]

            df_a = datasets[split_a]
            df_b = datasets[split_b]

            if "canonical_url" not in df_a.columns:
                continue

            urls_a = set(df_a["canonical_url"].dropna())
            urls_b = set(df_b["canonical_url"].dropna())

            overlap = urls_a.intersection(urls_b)

            print(
                f"{split_a} vs {split_b}: "
                f"{len(overlap)} overlapping canonical URLs"
            )

    print("\nAudit completed.")


if __name__ == "__main__":
    audit_dataset()
