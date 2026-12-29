"""Tests for scripts/build_dataset.py (run with: pytest -q)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_dataset as bd  # noqa: E402


def norm(url):
    rec, why = bd.normalize_url(url)
    return rec, why


def test_normalisation_lowercases_host_and_drops_default_port_and_root_slash():
    rec, _ = norm("HTTP://WWW.Example.COM:80/")
    assert rec["url"] == "http://www.example.com"
    assert rec["had_www"] and not rec["has_path"]


def test_scheme_and_www_variants_share_one_dedup_key():
    keys = {norm(u)[0]["key"] for u in (
        "https://www.site.com/a?x=1", "http://site.com/a?x=1", "site.com/a?x=1#frag")}
    assert len(keys) == 1


def test_userinfo_is_preserved_because_it_is_a_phishing_signal():
    rec, _ = norm("http://paypal.com@evil.example.net/x")
    assert rec["url"] == "http://paypal.com@evil.example.net/x"
    assert rec["host"] == "evil.example.net"


def test_ipv6_literal_is_kept_in_brackets():
    rec, _ = norm("http://[2001:db8::1]/p")
    assert rec["url"] == "http://[2001:db8::1]/p"


@pytest.mark.parametrize("bad,reason", [
    ("", "empty"), ("nan", "empty"), ("has space.com/x", "whitespace"),
    ("ftp://files.example.org/a", "non_http_scheme"),
    ("http://" + "a" * 3000 + ".com", "too_long"),
    ("http://", "no_host"),
])
def test_unusable_urls_are_dropped_with_a_reason(bad, reason):
    rec, why = norm(bad)
    assert rec is None and why == reason


def test_model_url_removes_scheme_and_www_only():
    assert bd.model_url("https://www.a.com/p?q=1") == "a.com/p?q=1"
    assert bd.model_url("http://sub.a.com") == "sub.a.com"


def test_registered_domain_treats_private_suffix_tenants_separately():
    assert bd.registered_domain("a.workers.dev") != bd.registered_domain("b.workers.dev")
    assert bd.registered_domain("www.foo.co.uk") == "foo.co.uk"
    assert bd.registered_domain("192.168.0.5") == "192.168.0.5"


def test_map_labels_numeric_uses_phish_value():
    s = pd.Series(["1", "0", "1"])
    assert bd.map_labels(s, 0, "t").tolist() == [0, 1, 0]   # 0 = phishing in this source
    assert bd.map_labels(s, 1, "t").tolist() == [1, 0, 1]


def test_map_labels_refuses_unconfirmed_convention():
    with pytest.raises(SystemExit):
        bd.map_labels(pd.Series(["0", "1"]), None, "t")


def test_map_labels_words():
    s = pd.Series(["Phishing", "legitimate", "benign"])
    assert bd.map_labels(s, None, "t").tolist() == [1, 0, 0]


def test_end_to_end_conflicts_and_duplicates(tmp_path, monkeypatch):
    ext = tmp_path / "external"
    (ext / "a").mkdir(parents=True)
    (ext / "b").mkdir(parents=True)
    pd.DataFrame({"URL": ["http://same.com/x", "http://ok.com/y", "http://dup.com/z"],
                  "label": [0, 1, 0]}).to_csv(ext / "a" / "a.csv", index=False)   # 0 = phishing
    pd.DataFrame({"url": ["http://same.com/x", "https://www.dup.com/z"],
                  "label": [1, 1]}).to_csv(ext / "b" / "b.csv", index=False)      # 1 = phishing
    monkeypatch.setattr(bd, "EXTERNAL_DIR", ext)
    monkeypatch.setattr(bd, "SOURCES", {
        "a": {"pattern": "a/*.csv", "url_cols": ["URL"], "label_cols": ["label"], "phish_value": 0},
        "b": {"pattern": "b/*.csv", "url_cols": ["url"], "label_cols": ["label"], "phish_value": 1},
    })
    out = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["build_dataset", "--out", str(out),
                                      "--report-dir", str(tmp_path / "rep"), "--sources", "a,b"])
    bd.main()
    df = pd.read_csv(out)
    # same.com/x: phishing in 'a' (label 0 -> 1) and phishing in 'b' -> duplicate, kept once.
    # Make a real conflict check separately below.
    assert df["url"].is_unique
    assert "http://ok.com/y" in set(df["url"])
    assert df.loc[df["url"] == "http://ok.com/y", "label"].iloc[0] == 0
    assert df["label"].isin([0, 1]).all()
    assert len(df) == 3  # same.com/x, ok.com/y, dup.com/z (dup.com merged with its www variant)


def test_conflicting_labels_are_removed(tmp_path, monkeypatch):
    ext = tmp_path / "external"
    (ext / "a").mkdir(parents=True)
    (ext / "b").mkdir(parents=True)
    pd.DataFrame({"url": ["http://c.com/q", "http://keep.com"], "label": [1, 1]}).to_csv(ext / "a" / "a.csv", index=False)
    pd.DataFrame({"url": ["https://www.c.com/q"], "label": [0]}).to_csv(ext / "b" / "b.csv", index=False)
    monkeypatch.setattr(bd, "EXTERNAL_DIR", ext)
    monkeypatch.setattr(bd, "SOURCES", {
        "a": {"pattern": "a/*.csv", "url_cols": ["url"], "label_cols": ["label"], "phish_value": 1},
        "b": {"pattern": "b/*.csv", "url_cols": ["url"], "label_cols": ["label"], "phish_value": 1},
    })
    out = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["build_dataset", "--out", str(out), "--report-dir", str(tmp_path / "rep"), "--sources", "a,b"])
    bd.main()
    df = pd.read_csv(out)
    assert list(df["url"]) == ["http://keep.com"]   # c.com/q: phishing in a, legitimate in b -> dropped


def test_rows_with_missing_labels_or_urls_are_skipped_not_fatal(tmp_path, monkeypatch, capsys):
    ext = tmp_path / "external"
    (ext / "m").mkdir(parents=True)
    pd.DataFrame({"url": ["http://a.com/x", "http://b.com", None, "http://c.com/y"],
                  "label": ["Phishing", "Legitimate", "Phishing", None]}).to_csv(ext / "m" / "m.csv", index=False)
    monkeypatch.setattr(bd, "EXTERNAL_DIR", ext)
    monkeypatch.setattr(bd, "SOURCES", {
        "m": {"pattern": "m/*.csv", "url_cols": ["url"], "label_cols": ["label"], "phish_value": None}})
    out = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["build_dataset", "--out", str(out),
                                      "--report-dir", str(tmp_path / "rep"), "--sources", "m"])
    bd.main()
    df = pd.read_csv(out)
    assert sorted(df["url"]) == ["http://a.com/x", "http://b.com"]
    assert df.set_index("url")["label"].to_dict() == {"http://a.com/x": 1, "http://b.com": 0}
    assert "skipped 2 rows" in capsys.readouterr().out


def test_unknown_label_words_give_a_readable_error():
    with pytest.raises(SystemExit) as exc:
        bd.map_labels(pd.Series(["phishing", "suspicious", None]), None, "t")
    assert "suspicious" in str(exc.value)
