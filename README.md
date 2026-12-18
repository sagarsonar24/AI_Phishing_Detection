# AI-Based Phishing Website Detection — Starter Project

Starter scaffold for the agreed stack: Python, FastAPI, HTML/CSS/JS, MySQL.
This is a development foundation, not a production-ready security product.

## Recommended data/model
- Dataset: `saidutta69/PhishTrap` (MIT; balanced URL-feature dataset; see Hugging Face dataset card).
- Lightweight pretrained model: `CrabInHoney/urlbert-tiny-v6`, classification head `phiusiil_phishing_url`.
- The pretrained head is binary. The app maps uncertain probabilities to `SUSPICIOUS` as a policy layer; this is not a third trained class.
- Do not visit dataset URLs. Treat them as untrusted strings.

## Setup (Windows PowerShell)
1. Install Python 3.10 or 3.11 and MySQL 8.0+.
2. Extract this folder.
3. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install packages:
   ```powershell
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env` and set your MySQL connection.
6. Create the database using your Phase 3.2 SQL script.
7. Start the API:
   ```powershell
   uvicorn app.main:app --reload
   ```
8. Open `http://127.0.0.1:8000` and API docs at `http://127.0.0.1:8000/docs`.

## Dataset download
```powershell
python scripts/download_dataset.py
```
This downloads the Hugging Face dataset to `data/raw/`. Inspect its splits and columns before training.

## Pretrained model
The project includes `app/ml/urlbert_predictor.py`. First use downloads the model files from Hugging Face:
`CrabInHoney/urlbert-tiny-v6`, head `phiusiil_phishing_url`.

The model is a small URL encoder (about 2.03M parameters) with published classification heads. Its model card reports evaluation metrics on its benchmark; those metrics are not a guarantee of performance on your own data.

Run a test:
```powershell
python scripts/test_pretrained_model.py
```

## Important engineering notes
- This starter does not automatically open or fetch submitted URLs.
- Never browse to a phishing URL to test it.
- A URL-only model cannot verify page contents, SSL validity, redirects or current domain reputation by itself.
- Do not expose the MySQL database to the public internet.
- Use HTTPS, secure secrets, rate limits, authentication, logging and SSRF protections before deployment.
- Validate the dataset's license and source freshness before academic or commercial reuse.
