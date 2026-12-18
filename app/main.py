from pathlib import Path
from urllib.parse import urlsplit
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl
from app.services.url_features import extract_features
from app.ml.urlbert_predictor import predict_url

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="AI-Based Phishing Website Detection", version="0.1.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

class ScanRequest(BaseModel):
    url: str

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok", "service": "phishing-detection-api"}

@app.post("/api/scan")
def scan(request: ScanRequest):
    raw = request.url.strip()
    try:
        parsed = urlsplit(raw)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("URL must include http:// or https:// and a hostname.")
        # Accessing .port validates malformed ports.
        _ = parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    features = extract_features(raw)
    try:
        prediction = predict_url(raw)
    except Exception as exc:
        # Do not silently invent a classification if model loading fails.
        prediction = {
            "status": "model_unavailable",
            "message": "Feature extraction succeeded, but the pretrained model could not be loaded.",
            "detail": str(exc)[:300],
        }

    return {"url": raw, "features": features, "prediction": prediction}
