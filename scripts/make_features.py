"""Compute the v0.2 feature matrix for the combined dataset.

Reads  data/processed/combined_urls.csv   (made by build_dataset.py)
Writes data/processed/features.csv.gz     (not committed to git)
       reports/features_build/feature_summary.csv   (per-class feature means; safe to commit)

Features come from phishtrap.features.extract_features, the same function the web app
uses. The URL is never opened or fetched.

    python scripts/make_features.py
    python scripts/make_features.py --limit 20000     # quick trial run
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phishtrap.features import FEATURE_NAMES, InvalidURL, extract_vector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "combined_urls.csv"))
    ap.add_argument("--output", default=str(ROOT / "data" / "processed" / "features.csv.gz"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports" / "features_build"))
    ap.add_argument("--limit", type=int, default=None, help="only process the first N rows")
    args = ap.parse_args()

    df = pd.read_csv(args.input, usecols=["url_model", "label", "source", "registered_domain"])
    if args.limit:
        df = df.head(args.limit)
    n = len(df)
    print(f"Computing {len(FEATURE_NAMES)} features for {n:,} URLs ...")

    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    ok = np.ones(n, dtype=bool)
    start = time.time()
    for i, url in enumerate(df["url_model"].tolist()):
        try:
            X[i] = extract_vector(url)
        except InvalidURL:
            ok[i] = False
        if (i + 1) % 100_000 == 0:
            print(f"  {i + 1:,} / {n:,}  ({time.time() - start:.0f}s)")

    failed = int((~ok).sum())
    out = pd.concat(
        [df[["label", "source", "registered_domain"]].reset_index(names="row_id"),
         pd.DataFrame(X, columns=FEATURE_NAMES)], axis=1)[ok]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = out.groupby("label")[FEATURE_NAMES].mean().T
    summary.columns = ["mean_legitimate", "mean_phishing"] if list(summary.columns) == [0, 1] else summary.columns
    summary.round(4).to_csv(report_dir / "feature_summary.csv")

    print(f"\nSaved {len(out):,} rows to {out_path}  ({failed:,} rows could not be featurised)")
    print(f"Per-class feature means: {report_dir / 'feature_summary.csv'}")
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
