from pathlib import Path
from datasets import load_dataset

OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def main():
    ds = load_dataset("saidutta69/PhishTrap")
    print(ds)
    for split_name, split in ds.items():
        path = OUT / f"phishtrap_{split_name}.csv"
        split.to_csv(path)
        print(f"Saved {path} ({len(split)} rows)")
    print("Review the dataset card, columns, label mapping and split composition before training.")

if __name__ == "__main__":
    main()
