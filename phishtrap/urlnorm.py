"""URL normalisation shared by dataset building, training and the web app.

SAFETY: string processing only. Nothing here opens, resolves or fetches a URL, and
tldextract runs on its bundled suffix list (no network).
"""
from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urlsplit

import tldextract

SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_URL_LEN = 2048

# Private suffixes (workers.dev, appspot.com, github.io ...) count as suffixes, so
# each tenant ("foo.workers.dev") is its own registered domain.
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
)


def normalize_url(raw) -> tuple[dict | None, str | None]:
    """Return (record, None) for a usable URL, or (None, reason) if it is dropped."""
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
        # "ht!tp://x.com" is garbage, but "evil.com/r?u=http://x.com" is a scheme-less
        # URL with an embedded URL, which is legitimate input.
        before_first_sep = s.split("://", 1)[0]
        if "://" in s and not re.search(r"[/?#]", before_first_sep):
            return None, "bad_scheme"
        s = "http://" + s  # scheme-less input: parse as http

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


def model_url(url: str) -> str:
    """URL without scheme and without a leading 'www.' (these leak the label in our data)."""
    return re.sub(r"^https?://(www\.)?", "", url, flags=re.IGNORECASE)


@lru_cache(maxsize=200_000)
def split_host(host: str):
    """tldextract result for a host (cached)."""
    return _EXTRACT(host)


def registered_domain(host: str) -> str:
    ext = split_host(host)
    if hasattr(ext, "top_domain_under_public_suffix"):  # tldextract >= 5.3
        value = ext.top_domain_under_public_suffix
    else:
        value = ext.registered_domain
    return value or host  # IP addresses have no registered domain


def to_model_form(raw) -> str | None:
    """Raw user/dataset URL -> the canonical scheme-less, www-less string, or None if unusable."""
    rec, _ = normalize_url(raw)
    return None if rec is None else model_url(rec["url"])
