import math
import re
import ipaddress
from urllib.parse import urlparse, parse_qs

# ==================================================
# URL FEATURE EXTRACTOR
# ==================================================

TRUSTED_TLDS = {
    "com", "org", "net", "edu", "gov", "mil",
    "int", "in", "uk", "us", "de", "fr", "jp",
    "au", "ca", "co", "io"
}

FEATURE_NAMES = [
    "url_length",
    "hyphen_count",
    "digit_count",
    "subdomain_count",
    "trusted_tld",
    "protocol_exists",
    "special_char_count",
    "entropy",
    "path_depth",
    "domain_length",
    "is_domain_ip",
    "has_double_slash_redirect",
    "tld_length",
    "query_param_count",
    "path_length"
]


# --------------------------------------------------
# ENTROPY
# --------------------------------------------------

def calculate_entropy(text):
    if not text:
        return 0.0

    probabilities = [
        text.count(char) / len(text)
        for char in set(text)
    ]

    return -sum(
        p * math.log2(p)
        for p in probabilities
        if p > 0
    )


# --------------------------------------------------
# NORMALIZE FOR PARSING
# --------------------------------------------------

def normalize_for_parsing(url):

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        return "http://" + url

    return url


# --------------------------------------------------
# EXTRACT FEATURES
# --------------------------------------------------

def extract_features(url):

    # Preserve original user input
    original_url = url.strip()

    if not original_url:
        raise ValueError("URL cannot be empty.")

    # Parsing URL (scheme may be added for parsing only)
    parsing_url = normalize_for_parsing(original_url)
    parsed = urlparse(parsing_url)

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("Invalid URL: hostname could not be extracted.")

    hostname = hostname.lower().rstrip(".")
    path = parsed.path or ""

    host_parts = hostname.split(".")
    tld = host_parts[-1] if len(host_parts) >= 2 else ""

    # --------------------------------------------------
    # IP ADDRESS DETECTION
    # --------------------------------------------------

    is_domain_ip = 0

    try:
        ipaddress.ip_address(hostname)
        is_domain_ip = 1
    except ValueError:
        pass

    # --------------------------------------------------
    # SUBDOMAIN COUNT
    # --------------------------------------------------

    if is_domain_ip:
        subdomain_count = 0
    else:
        subdomain_count = max(len(host_parts) - 2, 0)

    # --------------------------------------------------
    # PROTOCOL
    # Based on original URL
    # --------------------------------------------------

    protocol_exists = int(
        bool(re.match(
            r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
            original_url
        ))
    )

    # --------------------------------------------------
    # SPECIAL CHARACTERS
    # --------------------------------------------------

    special_char_count = sum(
        not char.isalnum()
        for char in original_url
    )

    # --------------------------------------------------
    # QUERY PARAMETERS
    # --------------------------------------------------

    query_params = parse_qs(
        parsed.query,
        keep_blank_values=True
    )

    query_param_count = len(query_params)

    # --------------------------------------------------
    # PATH FEATURES
    # --------------------------------------------------

    path_depth = len([
        segment
        for segment in path.split("/")
        if segment
    ])

    path_length = len(path)

    has_double_slash_redirect = int("//" in path)

    # --------------------------------------------------
    # TLD
    # --------------------------------------------------

    trusted_tld = int(tld in TRUSTED_TLDS)
    tld_length = len(tld)

    # --------------------------------------------------
    # FEATURE DICTIONARY
    # --------------------------------------------------

    features = {
        "url_length": len(original_url),
        "hyphen_count": original_url.count("-"),
        "digit_count": sum(char.isdigit() for char in original_url),
        "subdomain_count": subdomain_count,
        "trusted_tld": trusted_tld,
        "protocol_exists": protocol_exists,
        "special_char_count": special_char_count,
        "entropy": calculate_entropy(original_url),
        "path_depth": path_depth,
        "domain_length": len(hostname),
        "is_domain_ip": is_domain_ip,
        "has_double_slash_redirect": has_double_slash_redirect,
        "tld_length": tld_length,
        "query_param_count": query_param_count,
        "path_length": path_length
    }

    # Return features in the exact model order
    return {
        feature: features[feature]
        for feature in FEATURE_NAMES
    }


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_urls = [
        "https://www.google.com",
        "https://github.com/openai",
        "http://192.168.1.1/login",
        "https://example.com/login?id=123&user=test",
        "secure-login-example.com"
    ]

    for test_url in test_urls:

        print("\n" + "=" * 70)
        print("URL:", test_url)
        print("=" * 70)

        try:
            result = extract_features(test_url)

            for feature, value in result.items():
                print(f"{feature:30} : {value}")

        except Exception as error:
            print("Error:", error)