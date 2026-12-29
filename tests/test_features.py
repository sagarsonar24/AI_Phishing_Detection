"""Tests for phishtrap/features.py (run with: python -m pytest tests -q).

tests/golden_features.json holds full feature vectors that were checked by hand when
they were created. If you change a feature on purpose, regenerate that file deliberately
(see the comment in test_golden_vectors) and say why in the commit message.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phishtrap.features import FEATURE_NAMES, InvalidURL, extract_features, extract_vector  # noqa: E402
from phishtrap.urlnorm import to_model_form  # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "golden_features.json").read_text())
COMBINED = ROOT / "data" / "processed" / "combined_urls.csv"


def test_feature_names_are_unique_and_match_output_order():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    feats = extract_features("https://example.com/a")
    assert list(feats) == FEATURE_NAMES
    assert extract_vector("https://example.com/a") == list(feats.values())


@pytest.mark.parametrize("url", list(GOLDEN))
def test_golden_vectors(url):
    # To regenerate on purpose: json.dump({u: extract_features(u) for u in GOLDEN}, ...)
    got = extract_features(url)
    for name, expected in GOLDEN[url].items():
        assert got[name] == pytest.approx(expected, abs=1e-6), f"{name} for {url}"


def test_hand_checked_values_github_issue_url():
    f = extract_features("https://github.com/openai/openai-python/issues/1?tab=x")
    assert f["url_length"] == 46          # github.com(10) + path(30) + ?tab=x(6)
    assert f["host_length"] == 10 and f["domain_label_length"] == 6
    assert f["subdomain_count"] == 0 and f["suffix_length"] == 3 and f["tld_is_common"] == 1
    assert f["path_length"] == 30 and f["path_depth"] == 4
    assert f["query_length"] == 5 and f["query_param_count"] == 1
    assert f["suspicious_keyword_count"] == 0
    assert f["brand_in_domain_unofficial"] == f["brand_in_subdomain_unofficial"] == f["brand_in_path_unofficial"] == 0


def test_hand_checked_values_phishing_style_url():
    f = extract_features("http://secure-paypal-verify.account-update.example.xyz/login.php?id=8841")
    assert f["host_length"] == 47 and f["url_length"] == 65
    assert f["subdomain_count"] == 2 and f["host_hyphen_count"] == 3 and f["host_dot_count"] == 3
    assert f["suspicious_keyword_count"] == 5   # login, verify, secure, account, update
    assert f["path_ext_script"] == 1 and f["tld_is_common"] == 0
    assert f["brand_in_subdomain_unofficial"] == 1


def test_scheme_www_case_and_fragment_do_not_change_features():
    variants = ["https://www.Example.com/a?b=1", "http://example.com/a?b=1",
                "EXAMPLE.com/a?b=1#frag", "http://www.example.com:80/a?b=1"]
    vectors = [extract_vector(u) for u in variants]
    assert all(v == vectors[0] for v in vectors)


def test_special_hosts():
    ip = extract_features("http://192.168.0.5:8080/admin/")
    assert ip["host_is_ip"] == 1 and ip["has_port"] == 1 and ip["suffix_length"] == 0
    assert ip["subdomain_count"] == 0 and ip["domain_label_length"] == 0
    tenant = extract_features("http://x.workers.dev/a")
    assert tenant["is_private_suffix"] == 1 and tenant["suffix_length"] == 11
    assert extract_features("http://xn--pypal-4ve.com/")["has_punycode"] == 1
    assert extract_features("https://bit.ly/3xYz")["is_shortener"] == 1
    assert extract_features("http://paypal.com@evil.example.net/x")["has_userinfo"] == 1


def test_brand_features_separate_official_from_lookalike():
    assert extract_features("https://www.paypal.com/signin")["brand_in_domain_unofficial"] == 0
    assert extract_features("https://amazon.in/dp/x")["brand_in_path_unofficial"] == 0
    assert extract_features("http://paypal-secure-login.xyz/")["brand_in_domain_unofficial"] == 1
    assert extract_features("http://paypal.com@evil.example.net/x")["brand_in_subdomain_unofficial"] == 1
    assert extract_features("https://sites.google.com/site/paypal-login")["brand_in_path_unofficial"] == 1
    # short brand names must match whole tokens only ('chase' inside 'purchase' is not a hit)
    assert extract_features("https://www.example.com/purchase/cart")["brand_in_path_unofficial"] == 0


def test_scheme_less_url_with_embedded_url_is_valid_input():
    f = extract_features("evil.com/redir?u=http://x.com")
    assert f["has_embedded_url"] == 1 and f["domain_label_length"] == 4


@pytest.mark.parametrize("bad", ["", "   ", "ftp://x.com", "has space.com/x", "http://", "ht!tp://x.com", None])
def test_invalid_input_raises_invalidurl_not_a_traceback(bad):
    with pytest.raises(InvalidURL):
        extract_features(bad)


def test_very_long_url_is_rejected_cleanly():
    with pytest.raises(InvalidURL):
        extract_features("http://example.com/" + "a" * 3000)


@pytest.mark.skipif(not COMBINED.exists(), reason="run scripts/build_dataset.py first")
def test_training_form_and_serving_form_agree_on_real_dataset_rows():
    """The `url_model` column (used for training) and the raw `url` column (what a user
    would paste into the app) must give identical features, and neither may fail."""
    df = pd.read_csv(COMBINED, usecols=["url", "url_model"]).sample(n=min(1000, len(pd.read_csv(COMBINED, usecols=["url"]))), random_state=0)
    for url, url_model in zip(df["url"], df["url_model"]):
        assert extract_vector(url) == extract_vector(url_model), url
        assert to_model_form(url_model) == url_model, url_model   # normalisation is idempotent
