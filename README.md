# PhishTrap: AI-Based Phishing URL Detection

A machine-learning prototype that estimates whether a URL looks like phishing, using features extracted from the URL string only. It does not open or fetch the submitted URL.

**Status:** `v0.1-baseline` (a working prototype with known limitations, listed below). `v0.2` is in progress: a rebuilt dataset, a single shared feature extractor, domain-grouped splits and cross-dataset evaluation.

**Stack:** Python, scikit-learn, FastAPI, HTML/CSS/JS, MySQL (database integration is planned, not yet wired in).

## What it does

1. A user enters a URL in the web page.
2. The backend validates it and extracts numeric URL features.
3. A trained classifier returns a phishing probability.
4. The app shows a result. It never claims a URL is "safe". A URL-only model cannot verify page content, certificates or domain reputation.

## Results (v0.1, validation set only)

The test set has **not** been evaluated yet. It is reserved for the final model.

| Model | Train acc. | Val. acc. | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest baseline | 93.47% | 85.43% | 86.50% | 83.96% | 85.21% | 92.12% |
| Random Forest, tuned (threshold 0.45) | n/a | 86.10% | 86.24% | 85.90% | 86.07% | 93.31% |

- Tuned hyperparameters: `max_depth=12`, `min_samples_leaf=3`, `max_features=0.7`, `n_estimators=200`.
- Data: 19,956 URLs split 13,970 / 2,992 / 2,994 (train / validation / test), balanced between classes. No URL overlaps between splits.
- The tuned model improves validation accuracy by about 0.67 points, which is smaller than the spread across cross-validation folds (about 0.9 points), so it is not a clear improvement.
- Reports, confusion matrices and plots are in `reports/`.

## Known limitations (found by auditing my own v0.1)

These are the reasons v0.2 exists.

- **The dataset contains hostnames only.** Fewer than 0.2% of rows have a path or query string, so the path and query features carry almost no signal.
- **Labels are tied to the data source.** Almost all legitimate rows come from a popularity ranking (Tranco) and almost all phishing rows from a phishing database. The model largely learns "short popular domain vs. unusual or free-hosting hostname".
- **It misjudges realistic URLs.** A manual check showed the tuned model flagging legitimate URLs with paths or query strings (for example a GitHub issue page or an Amazon product page) as phishing.
- **Training and serving features do not match.** The extractor used by the scripts computes `tld_length` and `trusted_tld` differently from the dataset, so some inputs differ from what the model was trained on.
- **The app and the model are not connected yet.** The web app currently calls a pretrained URL model (`CrabInHoney/urlbert-tiny-v6`). The Random Forest above is run from `scripts/predict_url.py`.
- **15 of 16 features are used.** `has_at_symbol` is constant in the data and was dropped.

## Roadmap

- [ ] Build a larger, deduplicated dataset from several sources, including legitimate URLs with paths and queries
- [ ] One shared feature extractor for training and the app, with a test that reproduces stored feature values
- [ ] Domain-grouped train/validation/test splits
- [ ] Richer features (brand mismatch, hosting-platform flags, punycode, path and query structure)
- [ ] Compare logistic regression, Random Forest, XGBoost and a small neural network on the same splits
- [ ] Calibrated probabilities and a cost-based decision threshold
- [ ] Cross-dataset evaluation and a time-based test on fresh phishing feeds
- [ ] Single evaluation on the held-out test set
- [ ] Connect the chosen model to the app, with a risk band and top contributing features
- [ ] Save scan history to MySQL, with query values masked
- [ ] Unit tests and pinned dependencies

## Project structure

```
app/            FastAPI app (API, templates, static files, URL feature service)
scripts/        data audit, preprocessing, EDA, training, tuning, evaluation
reports/        EDA, feature quality, model evaluation outputs
data/           placeholders only; datasets are not committed (see below)
models/         placeholder; trained models are not committed
database/       notes for the planned MySQL schema
docs/           research paper (PDF)
```

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env     # then set your MySQL connection
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> (API docs at `/docs`). The first request may download the pretrained model files.

To reproduce the v0.1 pipeline, download the dataset into `data/raw/` with `python scripts/download_dataset.py`, then run the scripts in `scripts/` in this order: `preprocess_dataset.py`, `train_baseline.py`, `hyperparameter_optimization.py`, `threshold_analysis.py`.

## Data

- **v0.1:** `saidutta69/PhishTrap` on Hugging Face (see the dataset card for its licence and sources). Data files are not included in this repository.
- **Planned for v0.2:** PhiUSIIL (CC BY 4.0; label 1 means legitimate there, so labels are flipped on import) and other public sources. Each source and its licence will be listed here.

Never visit URLs from these datasets. Treat them as untrusted strings.

## Responsible use

This is an educational prototype, not a security product. A "legitimate" prediction does not mean a site is safe. Do not use it as the only defence against phishing.

## Authors

Sagar Sonar, MCA, Nirma University. See `docs/` for the research paper.
