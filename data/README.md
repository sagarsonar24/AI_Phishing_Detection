# Data

Datasets are **not** committed to this repository (see `.gitignore`). Download them yourself and put them where the table says. Never open any URL from these files; treat them as untrusted strings.

## Sources for the combined dataset (v0.2)

Record the download date, version and licence for every source before using it.

| Source | Put files in | Label convention in the source | Licence | Notes |
|---|---|---|---|---|
| PhiUSIIL Phishing URL Dataset (UCI id 967; also on Kaggle and Mendeley) | `data/external/phiusiil/` | 1 = legitimate, 0 = phishing | CC BY 4.0 (cite Prasad & Chandra, 2024, Computers & Security) | Use only the `URL` column. The other columns come from page content. |
| LegitPhish (Mendeley Data hx4m73v2sf, v2; article PMC12538017) | `data/external/legitphish/` | `ClassLabel`: 0 = phishing, 1 = legitimate (per the article) | article is CC BY 4.0; check the dataset page and record its licence here | Legitimate URLs come from Stack Overflow and Wikipedia, so they are less varied than real traffic. |
| Mendeley "Phishing URL dataset" (id vfszbj9b36) | `data/external/mendeley/` | **not confirmed yet** | check the dataset page and record it here | Run `python scripts/build_dataset.py --inspect`, read the sample URLs per label value, then pass `--phish-value mendeley=0` or `=1`. |

Date downloaded and version for each source: _fill in as you download_.

## Build the combined file

```powershell
python scripts/build_dataset.py --inspect                       # check columns and label values
python scripts/build_dataset.py --phish-value mendeley=1        # replace with the value you confirmed
```

Output: `data/processed/combined_urls.csv` with columns `url`, `url_model`, `label` (1 = phishing, 0 = legitimate), `source`, `registered_domain`, `has_path`, `has_query`, `url_length`. A summary is written to `reports/dataset_build/`, including leakage warnings (for example, if almost all phishing URLs use `http` and almost all legitimate ones use `https`). `url_model` is the URL without scheme and leading `www.`, for use if those details leak the label.

## Earlier data (v0.1)

`saidutta69/PhishTrap` on Hugging Face (19,956 hostname-only rows), downloaded with `scripts/download_dataset.py` into `data/raw/`. See the README for why v0.2 replaces it.
