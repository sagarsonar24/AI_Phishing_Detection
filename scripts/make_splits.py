"""Split the combined dataset into train / validation / test with NO shared domains.

Rows are grouped by `registered_domain` (private suffixes such as workers.dev count as
suffixes, so every tenant is its own group) and each group goes to exactly one split.
Stratified on source x label, so every split keeps the class and source mix.

Default: 20 folds -> 14 train (70%), 3 validation (15%), 3 test (15%), seed 42.

Reads  data/processed/combined_urls.csv
Writes data/processed/splits.csv           (row_id, split; not committed)
       reports/splits/split_summary.json   (seed, hash, counts, overlap checks; commit this)
       reports/splits/split_counts.csv

`row_id` is the row's position in combined_urls.csv, the same row_id that
make_features.py writes, so the two files join on it.

The test split must only be used once, for the final evaluation.

    python scripts/make_splits.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent


def assign_splits(df: pd.DataFrame, n_folds: int = 20, n_val: int = 3, n_test: int = 3,
                  seed: int = 42) -> pd.Series:
    """Return a Series of 'train' / 'val' / 'test', one per row of df (same order)."""
    if n_val + n_test >= n_folds:
        raise ValueError("n_val + n_test must be smaller than n_folds")
    strata = df["source"].astype(str) + "_" + df["label"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, strata, groups=df["registered_domain"])):
        fold[idx] = k
    order = np.random.default_rng(seed).permutation(n_folds)
    test_folds, val_folds = order[:n_test], order[n_test:n_test + n_val]
    split = np.full(len(df), "train", dtype=object)
    split[np.isin(fold, val_folds)] = "val"
    split[np.isin(fold, test_folds)] = "test"
    return pd.Series(split, index=df.index, name="split")


def domain_overlaps(df: pd.DataFrame, split: pd.Series) -> dict[str, int]:
    sets = {name: set(df.loc[split == name, "registered_domain"]) for name in ("train", "val", "test")}
    return {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "combined_urls.csv"))
    ap.add_argument("--output", default=str(ROOT / "data" / "processed" / "splits.csv"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports" / "splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=20)
    ap.add_argument("--val-folds", type=int, default=3)
    ap.add_argument("--test-folds", type=int, default=3)
    args = ap.parse_args()

    in_path = Path(args.input)
    df = pd.read_csv(in_path, usecols=["label", "source", "registered_domain"])
    df["registered_domain"] = df["registered_domain"].astype(str)
    print(f"Splitting {len(df):,} rows ({df['registered_domain'].nunique():,} registered domains) ...")

    split = assign_splits(df, args.folds, args.val_folds, args.test_folds, args.seed)
    overlaps = domain_overlaps(df, split)
    if any(overlaps.values()):
        raise SystemExit(f"BUG: shared domains between splits: {overlaps}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": np.arange(len(df)), "split": split.to_numpy()}).to_csv(out_path, index=False)

    overall_phish = df["label"].mean() * 100
    per_split = {}
    for name in ("train", "val", "test"):
        part = df[split == name]
        per_split[name] = {
            "rows": int(len(part)),
            "share_of_rows_pct": round(len(part) / len(df) * 100, 2),
            "phishing_share_pct": round(part["label"].mean() * 100, 2),
            "registered_domains": int(part["registered_domain"].nunique()),
        }
    counts = (df.assign(split=split).groupby(["split", "source", "label"]).size()
              .rename("rows").reset_index())
    largest = df["registered_domain"].value_counts().head(5)

    summary = {
        "seed": args.seed, "folds": args.folds, "val_folds": args.val_folds, "test_folds": args.test_folds,
        "combined_file": in_path.name,
        "combined_file_sha256": hashlib.sha256(in_path.read_bytes()).hexdigest(),
        "rows": int(len(df)), "registered_domains": int(df["registered_domain"].nunique()),
        "overall_phishing_share_pct": round(overall_phish, 2),
        "splits": per_split,
        "shared_registered_domains_between_splits": overlaps,
        "largest_domains_rows": {k: int(v) for k, v in largest.items()},
    }
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    counts.to_csv(report_dir / "split_counts.csv", index=False)

    print("\n=== Splits ===")
    print(pd.DataFrame(per_split).T.to_string())
    print("\nShared registered domains between splits:", overlaps)
    print(f"Overall phishing share: {overall_phish:.2f}%")
    for name, info in per_split.items():
        if abs(info["phishing_share_pct"] - overall_phish) > 2:
            print(f"WARNING: '{name}' phishing share differs from overall by more than 2 points")
    print(f"\nSaved {out_path} and reports in {report_dir}")


if __name__ == "__main__":
    sys.exit(main())
