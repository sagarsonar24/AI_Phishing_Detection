"""Tests for scripts/make_splits.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_splits as ms  # noqa: E402


def make_df(n_domains=4000, seed=0):
    rng = np.random.default_rng(seed)
    sizes = np.minimum(rng.zipf(1.8, n_domains), 300)         # a few very large domains
    rows = []
    for i, size in enumerate(sizes):
        source = ["a", "b", "c"][i % 3]
        label = int(rng.random() < (0.9 if source == "c" else 0.35))   # a domain has one label here
        rows += [(f"d{i}.com", source, label)] * int(size)
    return pd.DataFrame(rows, columns=["registered_domain", "source", "label"])


@pytest.fixture(scope="module")
def df_and_split():
    df = make_df()
    return df, ms.assign_splits(df, seed=42)


def test_no_registered_domain_appears_in_two_splits(df_and_split):
    df, split = df_and_split
    assert ms.domain_overlaps(df, split) == {"train&val": 0, "train&test": 0, "val&test": 0}


def test_split_sizes_are_close_to_70_15_15(df_and_split):
    df, split = df_and_split
    share = split.value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.03)
    assert share["val"] == pytest.approx(0.15, abs=0.03)
    assert share["test"] == pytest.approx(0.15, abs=0.03)


def test_class_balance_is_similar_in_every_split(df_and_split):
    df, split = df_and_split
    overall = df["label"].mean()
    for name in ("train", "val", "test"):
        assert df.loc[split == name, "label"].mean() == pytest.approx(overall, abs=0.04)


def test_same_seed_gives_same_split_and_other_seed_differs(df_and_split):
    df, split = df_and_split
    assert ms.assign_splits(df, seed=42).equals(split)
    assert not ms.assign_splits(df, seed=7).equals(split)


def test_bad_fold_settings_are_rejected(df_and_split):
    df, _ = df_and_split
    with pytest.raises(ValueError):
        ms.assign_splits(df, n_folds=5, n_val=3, n_test=3)
