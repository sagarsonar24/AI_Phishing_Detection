from urllib.parse import urlsplit, parse_qsl
import ipaddress
import math
from collections import Counter

def extract_features(url: str) -> dict:
    p = urlsplit(url)
    host = p.hostname or ""
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False

    labels = [part for part in host.split(".") if part]
    entropy = 0.0
    if url:
        counts = Counter(url)
        entropy = -sum((n / len(url)) * math.log2(n / len(url)) for n in counts.values())

    return {
        "url_length": len(url),
        "has_https": p.scheme.lower() == "https",
        "has_ip_address": is_ip,
        "special_char_count": sum(not c.isalnum() for c in url),
        "subdomain_count": max(0, len(labels) - 2),
        "domain_length": len(host),
        "path_depth": len([x for x in p.path.split("/") if x]),
        "query_param_count": len(parse_qsl(p.query, keep_blank_values=True)),
        "has_at_symbol": "@" in url,
        "entropy": round(entropy, 4),
    }
