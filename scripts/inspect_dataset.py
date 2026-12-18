
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

for split in ["train", "validation", "test"]:

    file_path = DATA_DIR / f"{split}.csv"

    df = pd.read_csv(file_path)

    print("\n" + "=" * 60)
    print(f"{split.upper()} DATASET")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 records:")
    print(df.head())

    print("\nStatistical summary:")
    print(df.describe())

    print("\nLabel distribution:")
    print(df["label"].value_counts())
