"""Shared URL feature extractor (v0.2): the ONLY place features are defined.

Both training and the web app call `extract_features`, so they cannot disagree.

SAFETY: string processing only. A URL is never opened, resolved or fetched.

Input can be any raw URL ("https://www.Example.com/a?b=1", "example.com/a?b=1", ...).
It is first reduced to a canonical scheme-less, www-less form (see urlnorm.py), so the
result never depends on http/https or a leading "www." (both leak the label in the
current training data).

Features are indicators for a classifier, not rules: each can occur on legitimate URLs.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

from .urlnorm import model_url, normalize_url, registered_domain, split_host

COMMON_TLDS = {"com", "net", "org", "edu", "gov", "int", "mil"}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
    "cutt.ly", "t.ly", "shorturl.at", "rb.gy", "tiny.cc", "lnkd.in", "wa.me", "s.id",
}

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "verify", "secure", "account", "update", "confirm", "password",
    "banking", "wallet", "billing", "webscr", "suspend", "unlock", "validate", "authenticate",
)

SCRIPT_EXTENSIONS = {"php", "asp", "aspx", "jsp", "cgi", "cfm"}
EXECUTABLE_EXTENSIONS = {"exe", "scr", "apk", "zip", "rar", "jar", "bat", "msi", "dmg", "iso", "vbs", "ps1"}

# brand -> extra official registered domains (a registered domain whose main label equals the
# brand, e.g. amazon.in or google.co.uk, is always treated as official). Hand-made heuristic:
# its value must be checked with an ablation, and it is not a complete list.
BRANDS: dict[str, set[str]] = {
    "paypal": {"paypal.me"},
    "google": {"gmail.com", "youtube.com", "googleapis.com", "gstatic.com", "goo.gl"},
    "microsoft": {"live.com", "office.com", "microsoftonline.com", "outlook.com", "bing.com",
                  "azure.com", "windows.com", "msn.com", "office365.com"},
    "apple": {"icloud.com", "itunes.com"},
    "amazon": {"amazonaws.com", "amzn.to", "a.co", "primevideo.com", "audible.com"},
    "facebook": {"fb.com", "messenger.com", "fbcdn.net"},
    "instagram": {"instagr.am"},
    "whatsapp": {"wa.me"},
    "netflix": {"nflxvideo.net"},
    "linkedin": {"lnkd.in"},
    "twitter": {"x.com", "t.co"},
    "ebay": set(),
    "dropbox": set(),
    "adobe": {"acrobat.com"},
    "docusign": set(),
    "chase": set(),
    "wellsfargo": set(),
    "bankofamerica": set(),
    "citibank": set(),
    "dhl": set(),
    "fedex": set(),
    "usps": set(),
    "sbi": {"onlinesbi.com", "onlinesbi.sbi", "sbicard.com"},
    "hdfcbank": {"hdfc.com"},
    "icicibank": {"icici.com"},
    "paytm": {"paytmbank.com"},
    "flipkart": set(),
}

FEATURE_NAMES: list[str] = [
    # whole URL
    "url_length", "digit_ratio", "special_char_ratio", "url_entropy",
    # host
    "host_length", "host_dot_count", "host_hyphen_count", "host_digit_ratio", "host_entropy",
    "subdomain_count", "longest_host_token", "domain_label_length", "domain_has_hyphen",
    "domain_digit_count", "suffix_length", "tld_is_common", "is_private_suffix",
    "host_is_ip", "has_punycode", "host_non_ascii", "has_userinfo", "has_port", "is_shortener",
    # path and query
    "path_length", "path_depth", "query_length", "query_param_count", "percent_encoded_count",
    "double_slash_in_path", "path_ext_script", "path_ext_executable", "has_embedded_url",
    # lexical / brand
    "suspicious_keyword_count", "brand_in_domain_unofficial", "brand_in_subdomain_unofficial",
    "brand_in_path_unofficial",
]


class InvalidURL(ValueError):
    """The input is not a usable http(s) URL. The message is a short machine-readable reason."""


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def _ratio(count: int, total: int) -> float:
    return count / total if total else 0.0


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _brand_hits(text: str) -> set[str]:
    """Brands mentioned in `text`. Long brands match as substrings (paypal-secure),
    short ones only as whole tokens (so 'chase' does not fire inside 'purchase')."""
    text = text.lower()
    tokens = set(re.split(r"[^a-z0-9]+", text))
    return {b for b in BRANDS if (b in text if len(b) >= 6 else b in tokens)}


def _unofficial(brands: set[str], domain_label: str, reg_domain: str) -> int:
    for b in brands:
        if domain_label != b and reg_domain not in BRANDS[b]:
            return 1
    return 0


def extract_features(raw_url: str) -> dict[str, float]:
    """Return {feature_name: value} in FEATURE_NAMES order. Raises InvalidURL."""
    rec, why = normalize_url(raw_url)
    if rec is None:
        raise InvalidURL(why or "invalid")
    canonical = model_url(rec["url"])  # host[:port]/path?query, no scheme, no leading www.

    parts = urlsplit("http://" + canonical)
    host = parts.hostname or ""
    path, query = parts.path, parts.query
    userinfo = parts.netloc.rpartition("@")[0] if "@" in parts.netloc else ""
    tail = path + (f"?{query}" if query else "")

    ext = split_host(host)
    reg_domain = registered_domain(host)
    is_ip = _is_ip(host)
    domain_label = "" if is_ip else ext.domain
    subdomain = "" if is_ip else ext.subdomain
    suffix = "" if is_ip else ext.suffix

    host_tokens = [t for t in re.split(r"[^a-z0-9]+", host) if t]
    segments = [seg for seg in path.split("/") if seg]
    last = segments[-1] if segments else ""
    file_ext = last.rsplit(".", 1)[-1].lower() if "." in last else ""
    params = [q for q in query.split("&") if q]
    lowered = canonical.lower()

    outside_domain = f"{subdomain}.{userinfo}"          # where a brand does not belong
    brands_domain = _brand_hits(domain_label)
    brands_sub = _brand_hits(outside_domain)
    brands_path = _brand_hits(tail)

    f = {
        "url_length": len(canonical),
        "digit_ratio": _ratio(sum(ch.isdigit() for ch in canonical), len(canonical)),
        "special_char_ratio": _ratio(sum(not ch.isalnum() for ch in canonical), len(canonical)),
        "url_entropy": _entropy(canonical),
        "host_length": len(host),
        "host_dot_count": host.count("."),
        "host_hyphen_count": host.count("-"),
        "host_digit_ratio": _ratio(sum(ch.isdigit() for ch in host), len(host)),
        "host_entropy": _entropy(host),
        "subdomain_count": len([lab for lab in subdomain.split(".") if lab]),
        "longest_host_token": max((len(t) for t in host_tokens), default=0),
        "domain_label_length": len(domain_label),
        "domain_has_hyphen": int("-" in domain_label),
        "domain_digit_count": sum(ch.isdigit() for ch in domain_label),
        "suffix_length": len(suffix),
        "tld_is_common": int(bool(suffix) and suffix.rsplit(".", 1)[-1] in COMMON_TLDS),
        "is_private_suffix": int(bool(getattr(ext, "is_private", False)) and not is_ip),
        "host_is_ip": int(is_ip),
        "has_punycode": int(any(lab.startswith("xn--") for lab in host.split("."))),
        "host_non_ascii": sum(ord(ch) > 127 for ch in host),
        "has_userinfo": int(bool(userinfo)),
        "has_port": int(parts.port is not None),
        "is_shortener": int(reg_domain in SHORTENERS),
        "path_length": len(path),
        "path_depth": len(segments),
        "query_length": len(query),
        "query_param_count": len(params),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", tail)),
        "double_slash_in_path": int("//" in path),
        "path_ext_script": int(file_ext in SCRIPT_EXTENSIONS),
        "path_ext_executable": int(file_ext in EXECUTABLE_EXTENSIONS),
        "has_embedded_url": int(re.search(r"https?(://|%3a%2f%2f|:%2f%2f)", tail.lower()) is not None),
        "suspicious_keyword_count": sum(k in lowered for k in SUSPICIOUS_KEYWORDS),
        "brand_in_domain_unofficial": _unofficial(brands_domain, domain_label, reg_domain),
        "brand_in_subdomain_unofficial": _unofficial(brands_sub, domain_label, reg_domain),
        "brand_in_path_unofficial": _unofficial(brands_path, domain_label, reg_domain),
    }
    return {name: f[name] for name in FEATURE_NAMES}


def extract_vector(raw_url: str) -> list[float]:
    """Feature values in FEATURE_NAMES order (what a model expects)."""
    return list(extract_features(raw_url).values())
