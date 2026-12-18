import os
from functools import lru_cache
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

REPO = os.getenv("PRETRAINED_MODEL_REPO", "CrabInHoney/urlbert-tiny-v6")
HEAD = os.getenv("PRETRAINED_MODEL_HEAD", "phiusiil_phishing_url")

@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForSequenceClassification.from_pretrained(
        REPO,
        subfolder=f"heads/{HEAD}",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model

def predict_url(url: str) -> dict:
    tokenizer, model = load_model()
    inputs = tokenizer(
        url,
        return_tensors="pt",
        truncation=True,
        max_length=getattr(model.config, "max_length", 256),
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    idx = int(torch.argmax(probs).item())
    label = model.config.id2label.get(idx, str(idx))
    confidence = float(probs[idx].item())

    # Keep model's binary output. "SUSPICIOUS" is a conservative
    # application policy for low-confidence cases, not a trained class.
    label_lower = label.lower()
    is_phish = any(term in label_lower for term in ("phish", "malicious", "unsafe"))
    if confidence < 0.70:
        classification = "SUSPICIOUS"
    else:
        classification = "PHISHING" if is_phish else "LEGITIMATE"

    return {
        "status": "ok",
        "model": REPO,
        "head": HEAD,
        "model_label": label,
        "classification": classification,
        "confidence": round(confidence, 5),
        "class_probabilities": {
            model.config.id2label.get(i, str(i)): round(float(p), 5)
            for i, p in enumerate(probs)
        },
        "note": "Binary pretrained prediction; SUSPICIOUS is a low-confidence policy bucket.",
    }
