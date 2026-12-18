import joblib
import sys
from pathlib import Path

import pandas as pd

from url_feature_extractor import extract_features, FEATURE_NAMES


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_optimized.pkl"

THRESHOLD = 0.45


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ==================================================
# PREDICT URL
# ==================================================

def predict_url(url):

    model = load_model()

    # Extract features
    features = extract_features(url)

    # Convert features to DataFrame
    input_data = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    # Predict class probabilities
    probabilities = model.predict_proba(input_data)[0]

    # Determine the probability of class 1
    classes = list(model.classes_)
    class_1_index = classes.index(1)

    class_1_probability = probabilities[class_1_index]

    # Apply selected threshold
    predicted_class = int(
        class_1_probability >= THRESHOLD
    )

    return {
        "url": url,
        "features": features,
        "class_0_probability": float(probabilities[classes.index(0)]),
        "class_1_probability": float(class_1_probability),
        "predicted_class": predicted_class,
        "threshold": THRESHOLD
    }


# ==================================================
# DISPLAY RESULT
# ==================================================

def display_result(result):

    print("\n" + "=" * 70)
    print("AI-BASED URL DETECTION RESULT")
    print("=" * 70)

    print(f"\nURL: {result['url']}")

    print("\nPrediction:")
    print(f"Predicted class: {result['predicted_class']}")

    print("\nProbability scores:")
    print(
        f"Class 0: "
        f"{result['class_0_probability'] * 100:.2f}%"
    )
    print(
        f"Class 1: "
        f"{result['class_1_probability'] * 100:.2f}%"
    )

    print(f"\nDecision threshold: {result['threshold']}")

    print("\nExtracted features:")
    for feature, value in result["features"].items():
        print(f"{feature:30}: {value}")

    print("=" * 70)


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    if len(sys.argv) > 1:

        url = sys.argv[1]

    else:

        url = input("Enter URL to analyze: ").strip()

    try:

        result = predict_url(url)
        display_result(result)

    except Exception as error:

        print("\nPrediction failed!")
        print("Error:", error)