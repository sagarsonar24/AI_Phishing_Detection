"""Build one combined, deduplicated phishing-URL dataset from several public sources.

Output labels: 1 = phishing, 0 = legitimate (whatever the source uses).

SAFETY: this script only processes URL *strings*. It never opens, resolves or
fetches any URL. (tldextract is configured with its bundled suffix list, so it
makes no network calls either.)

Typical use (from the project root):

    python scripts/build_dataset.py --inspect          # look at each file first
    python scripts/build_dataset.py                    # build the dataset
    python scripts/build_dataset.py --phish-value mendeley=1   # confirm a label convention

Inputs : data/external/<source>/*.csv   (not committed to git)
Outputs: data/processed/combined_urls.csv   (not committed to git)
         reports/dataset_build/            (small summary files, safe to commit)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = ROOT / "data" / "external"
OUT_FILE = ROOT / "data" / "processed" / "combined_urls.csv"
REPORT_DIR = ROOT / "reports" / "dataset_build"

# --------------------------------------------------------------------------
# Source configuration
# --------------------------------------------------------------------------
# phish_value = the number the SOURCE uses for "phishing" in a 0/1 label column.
#   None means "not confirmed yet": the script stops and asks you to check it
#   with --inspect and then pass --phish-value NAME=0 or NAME=1.
# Sources are listed in priority order: if the same URL appears in several
# sources, the first one listed is kept.
SOURCES: dict[str, dict] = {
    "phiusiil": {
        "pattern": "phiusiil/*.csv",
        "url_cols": ["URL", "url"],
        "label_cols": ["label", "Label"],
        "phish_value": 0,  # UCI page: label 1 = legitimate, 0 = phishing
    },
    "legitphish": {
        "pattern": "legitphish/*.csv",
        "url_cols": ["url", "URL", "Url"],
        "label_cols": ["ClassLabel", "Class Label", "class_label", "label", "Label", "class", "status"],
        "phish_value": 0,  # data article: phishing = 0, legitimate = 1
    },
    "mendeley": {
        "pattern": "mendeley/*.csv",
        "url_cols": ["url", "URL", "Url"],
        "label_cols": ["label", "Label", "class", "status", "type"],
        "phish_value": None,  # confirm with --inspect before use
    },
}

PHISH_WORDS = {"phishing", "phish", "malicious", "bad", "malware"}
LEGIT_WORDS = {"legitimate", "legit", "benign", "good", "safe", "normal"}

SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_URL_LEN = 2048

# Private suffixes (workers.dev, appspot.com, github.io ...) count as suffixes, so
# each tenant ("foo.workers.dev") is its own registered domain. Offline: no network.
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)


# --------------------------------------------------------------------------
# URL normalisation (string processing only)
# --------------------------------------------------------------------------
def normalize_url(raw) -> tuple[dict | None, str | None]:
    """Return (record, None) for a usable URL, or (None, reason) if dropped."""
    if raw is None:
        return None, "empty"
    s = str(raw).strip().strip("\"'")
    if not s or s.lower() == "nan":
        return None, "empty"
    if re.search(r"\s", s):
        return None, "whitespace"
    if len(s) > MAX_URL_LEN:
        return None, "too_long"
    if not SCHEME_RE.match(s):
        if "://" in s:
            return None, "bad_scheme"
        s = "http://" + s  # scheme-less input: parse as http (see README note)

    try:
        parts = urlsplit(s)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None, "unparseable"

    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        return None, "non_http_scheme"
    host = (host or "").rstrip(".")
    if not host:
        return None, "no_host"

    had_www = host.startswith("www.")
    host_txt = f"[{host}]" if ":" in host else host  # IPv6 literal
    port_txt = f":{port}" if port and port != DEFAULT_PORTS[scheme] else ""
    userinfo = parts.netloc.rpartition("@")[0] if "@" in parts.netloc else ""
    netloc = (f"{userinfo}@" if userinfo else "") + host_txt + port_txt

    path = "" if parts.path == "/" else parts.path
    query = parts.query
    url = f"{scheme}://{netloc}{path}" + (f"?{query}" if query else "")

    key_host = host[4:] if had_www else host
    key = f"{key_host}{port_txt}{path}" + (f"?{query}" if query else "")

    return {
        "url": url,
        "key": key,
        "host": host,
        "scheme": scheme,
        "had_www": had_www,
        "has_path": bool(path),
        "has_query": bool(query),
    }, None


@lru_cache(maxsize=200_000)
def registered_domain(host: str) -> str:
    ext = _EXTRACT(host)
    if hasattr(ext, "top_domain_under_public_suffix"):  # tldextract >= 5.3
        value = ext.top_domain_under_public_suffix
    else:
        value = ext.registered_domain
    return value or host  # IP addresses have no registered domain


def model_url(url: str) -> str:
    """URL without scheme and without a leading 'www.' (for leakage-safe features)."""
    return re.sub(r"^https?://(www\.)?", "", url, flags=re.IGNORECASE)


# --------------------------------------------------------------------------
# Loading and label mapping
# --------------------------------------------------------------------------
def read_csv_safe(path: Path, **kwargs) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not decode {path}")


def pick_col(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return None


def map_labels(raw: pd.Series, phish_value, where: str) -> pd.Series:
    """Map a source label column to 1 = phishing, 0 = legitimate."""
    s = raw.map(lambda v: "" if pd.isna(v) else str(v).strip().lower())
    uniq = set(s.unique())
    if uniq <= (PHISH_WORDS | LEGIT_WORDS):
        return s.isin(PHISH_WORDS).astype(int)
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.isna().any():
        bad = sorted(str(x) for x in (uniq - PHISH_WORDS - LEGIT_WORDS))[:8]
        raise SystemExit(
            f"[{where}] cannot interpret label values {bad}. "
            "Run with --inspect and extend PHISH_WORDS / LEGIT_WORDS."
        )
    if not set(numeric.unique()) <= {0, 1}:
        raise SystemExit(f"[{where}] numeric labels are not just 0/1: {sorted(set(numeric.unique()))[:8]}")
    if phish_value is None:
        raise SystemExit(
            f"[{where}] the phishing label value is not confirmed. Run --inspect, look at the "
            "sample URLs for each label value, then pass --phish-value NAME=0 or NAME=1 "
            "(or set it in SOURCES)."
        )
    return (numeric == phish_value).astype(int)


def label_from_filename(path: Path) -> int | None:
    name = path.stem.lower()
    if any(w in name for w in ("phish", "malicious")):
        return 1
    if any(w in name for w in ("legit", "benign", "good")):
        return 0
    return None


def defang(url: str, width: int = 70) -> str:
    return re.sub(r"^http", "hxxp", str(url))[:width]


def load_source(name: str, cfg: dict, phish_value, inspect: bool) -> pd.DataFrame | None:
    files = sorted(EXTERNAL_DIR.glob(cfg["pattern"]))
    if not files:
        print(f"[{name}] no files found at data/external/{cfg['pattern']} - skipping")
        return None

    frames = []
    for path in files:
        header = list(read_csv_safe(path, nrows=0).columns)
        url_col = pick_col(header, cfg["url_cols"])
        label_col = pick_col(header, cfg["label_cols"])
        rel = path.relative_to(ROOT) if ROOT in path.parents else path
        if url_col is None:
            raise SystemExit(f"[{name}] {rel}: no URL column among {header[:15]}")

        usecols = [url_col] + ([label_col] if label_col else [])
        df = read_csv_safe(path, usecols=usecols, dtype=str)
        df = df.rename(columns={url_col: "url_raw"})

        n_loaded = len(df)
        df = df.dropna(subset=["url_raw"] + ([label_col] if label_col else []))
        if len(df) < n_loaded and not inspect:
            print(f"[{name}] {path.name}: skipped {n_loaded - len(df):,} rows with a missing URL or label")

        if label_col:
            df = df.rename(columns={label_col: "label_raw"})
            if inspect:
                print(f"\n[{name}] {rel}  rows={len(df):,}  url_col={url_col!r}  label_col={label_col!r}")
                for val, grp in df.groupby("label_raw"):
                    print(f"   label value {val!r}: {len(grp):,} rows. samples:")
                    for u in grp["url_raw"].head(3):
                        print(f"      {defang(u)}")
                continue
            df["label"] = map_labels(df["label_raw"], phish_value, f"{name}:{path.name}")
        else:
            fixed = label_from_filename(path)
            if inspect:
                print(f"\n[{name}] {rel}  rows={len(df):,}  no label column; filename suggests "
                      f"{'phishing' if fixed == 1 else 'legitimate' if fixed == 0 else 'UNKNOWN'}")
                for u in df["url_raw"].head(3):
                    print(f"      {defang(u)}")
                continue
            if fixed is None:
                raise SystemExit(f"[{name}] {rel}: no label column and the file name does not say "
                                 "phishing/legitimate. Rename the file or add a label column.")
            df["label"] = fixed
        df["source"] = name
        frames.append(df[["url_raw", "label", "source"]])

    if inspect or not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
def structure_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    out = pd.DataFrame({
        "rows": g.size(),
        "pct_with_path": g["has_path"].mean() * 100,
        "pct_with_query": g["has_query"].mean() * 100,
        "pct_https": (df["scheme"].eq("https")).groupby([df[c] for c in by]).mean() * 100,
        "pct_www": g["had_www"].mean() * 100,
        "median_url_length": g["url_length"].median(),
    })
    return out.round(2).reset_index()


def leakage_warnings(df: pd.DataFrame) -> list[str]:
    warnings = []
    for label_name, cols in (("scheme https", "is_https"), ("leading www.", "had_www"),
                             ("has a path", "has_path"), ("has a query", "has_query")):
        shares = df.groupby("label")[cols].mean() * 100
        if {0, 1} <= set(shares.index) and abs(shares.loc[1] - shares.loc[0]) > 30:
            warnings.append(
                f"'{label_name}' differs a lot between classes "
                f"(phishing {shares.loc[1]:.1f}% vs legitimate {shares.loc[0]:.1f}%). "
                "A model could learn this instead of phishing; consider using url_model."
            )
    for src, grp in df.groupby("source"):
        if grp["label"].nunique() < 2:
            only = "phishing" if grp["label"].iloc[0] == 1 else "legitimate"
            warnings.append(f"Source '{src}' contains only {only} URLs, so the label is tied to the source.")
    return warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", action="store_true",
                    help="print columns, label values and defanged sample URLs, then exit")
    ap.add_argument("--sources", default=",".join(SOURCES), help="comma-separated subset to use")
    ap.add_argument("--phish-value", action="append", default=[], metavar="NAME=0|1",
                    help="override which numeric label means phishing in a source")
    ap.add_argument("--out", default=str(OUT_FILE))
    ap.add_argument("--report-dir", default=str(REPORT_DIR))
    args = ap.parse_args()

    overrides = {}
    for item in args.phish_value:
        name, _, val = item.partition("=")
        if name not in SOURCES or val not in ("0", "1"):
            raise SystemExit(f"bad --phish-value {item!r}; use NAME=0 or NAME=1 with NAME in {list(SOURCES)}")
        overrides[name] = int(val)

    chosen = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown source(s): {unknown}")

    frames = []
    for name in chosen:  # SOURCES order = priority order for duplicates
        cfg = SOURCES[name]
        pv = overrides.get(name, cfg["phish_value"])
        df = load_source(name, cfg, pv, args.inspect)
        if df is not None:
            frames.append(df)
    if args.inspect:
        return
    if not frames:
        raise SystemExit("No data loaded. Put CSV files under data/external/<source>/ first.")

    raw = pd.concat(frames, ignore_index=True)
    loaded = raw.groupby("source").size()

    # 1. normalise every URL (strings only)
    records, reasons, keep_idx = [], {}, []
    for i, (u, src) in enumerate(zip(raw["url_raw"], raw["source"])):
        rec, why = normalize_url(u)
        if rec is None:
            reasons.setdefault(src, {}).setdefault(why, 0)
            reasons[src][why] += 1
        else:
            records.append(rec)
            keep_idx.append(i)
    norm = pd.DataFrame(records)
    norm["label"] = raw["label"].to_numpy()[keep_idx]
    norm["source"] = raw["source"].to_numpy()[keep_idx]
    after_norm = norm.groupby("source").size()

    # 2. URLs that appear with conflicting labels are ambiguous: drop all copies
    nunique = norm.groupby("key")["label"].transform("nunique")
    conflicts = norm[nunique > 1]
    n_conflict_keys = conflicts["key"].nunique()
    norm = norm[nunique == 1]

    # 3. remove duplicates (first source in priority order wins)
    before_dedup = len(norm)
    norm = norm.drop_duplicates(subset="key", keep="first").reset_index(drop=True)
    n_duplicates = before_dedup - len(norm)

    # 4. derived columns
    norm["url_length"] = norm["url"].str.len()
    norm["is_https"] = norm["scheme"].eq("https")
    norm["registered_domain"] = [registered_domain(h) for h in norm["host"]]
    norm["url_model"] = [model_url(u) for u in norm["url"]]

    out_cols = ["url", "url_model", "label", "source", "registered_domain",
                "has_path", "has_query", "url_length"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    norm[out_cols].to_csv(out_path, index=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    # 5. report
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    per_source = pd.DataFrame({
        "loaded": loaded,
        "after_normalisation": after_norm,
        "kept_after_dedup": norm.groupby("source").size(),
        "phishing_share_pct": (norm.groupby("source")["label"].mean() * 100).round(2),
    }).fillna(0).astype({"loaded": int, "after_normalisation": int, "kept_after_dedup": int})
    by_source_label = structure_table(norm, ["source", "label"])
    by_label = structure_table(norm, ["label"])
    warns = leakage_warnings(norm)

    per_source.to_csv(report_dir / "per_source_counts.csv")
    by_source_label.to_csv(report_dir / "structure_by_source_and_label.csv", index=False)
    by_label.to_csv(report_dir / "structure_by_label.csv", index=False)
    summary = {
        "output_file": str(out_path.relative_to(ROOT)) if ROOT in out_path.parents else str(out_path),
        "sha256": sha,
        "rows": int(len(norm)),
        "phishing": int(norm["label"].sum()),
        "legitimate": int((norm["label"] == 0).sum()),
        "registered_domains": int(norm["registered_domain"].nunique()),
        "dropped_unusable_by_source": reasons,
        "conflicting_label_urls_removed": int(n_conflict_keys),
        "duplicates_removed": int(n_duplicates),
        "warnings": warns,
    }
    (report_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Per source ===")
    print(per_source.to_string())
    print("\n=== URL structure by class (percentages) ===")
    print(by_label.to_string(index=False))
    print(f"\nRows: {summary['rows']:,}  (phishing {summary['phishing']:,}, "
          f"legitimate {summary['legitimate']:,}), registered domains: {summary['registered_domains']:,}")
    print(f"Unusable rows dropped: {sum(sum(v.values()) for v in reasons.values()):,} | "
          f"conflicting-label URLs removed: {n_conflict_keys:,} | duplicates removed: {n_duplicates:,}")
    print(f"Saved {out_path}  (sha256 {sha[:12]}...)  and reports in {report_dir}")
    if warns:
        print("\nWARNINGS:")
        for w in warns:
            print(" -", w)


if __name__ == "__main__":
    sys.exit(main())
