from functools import lru_cache

import joblib

from src.config import CLASSIFIER_PATH
from src.document_processor import preprocess_text


@lru_cache(maxsize=1)
def load_classifier():
    """Load and cache the trained classification pipeline."""

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            "Trained subject classifier not found."
        )

    return joblib.load(CLASSIFIER_PATH)


def get_supported_subjects() -> list[str]:
    """Return the subjects supported by the trained model."""

    model = load_classifier()

    return model.classes_.tolist()


def classify_subject(text: str) -> str:
    """Predict the academic subject of a document."""

    processed_text = preprocess_text(text)

    if not processed_text:
        raise ValueError(
            "Cannot classify empty document text."
        )

    model = load_classifier()

    prediction = model.predict([processed_text])[0]

    return str(prediction)