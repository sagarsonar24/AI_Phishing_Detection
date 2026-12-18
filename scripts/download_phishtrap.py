
from pathlib import Path
from datasets import load_dataset

# Dataset repository
DATASET_NAME = "saidutta69/PhishTrap"

# Output directory
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset():

    print("=" * 60)
    print("PHISHTRAP DATASET DOWNLOADER")
    print("=" * 60)

    print("\nDownloading dataset...")

    dataset = load_dataset(DATASET_NAME)

    print("\nAvailable splits:")
    print(dataset)

    # Download and save each official split
    for split_name, split_data in dataset.items():

        df = split_data.to_pandas()

        output_file = RAW_DIR / f"{split_name}.csv"

        df.to_csv(output_file, index=False)

        print(f"\nSplit: {split_name}")
        print(f"Records: {len(df)}")
        print(f"Saved: {output_file}")

    print("\nDataset downloaded successfully!")


if __name__ == "__main__":
    download_dataset()
