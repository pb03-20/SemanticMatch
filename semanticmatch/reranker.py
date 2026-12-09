"""Match-probability rerankers over pair features: trained XGBoost, or a heuristic fallback."""
import json
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES


class XGBReranker:
    def __init__(self, path: Path):
        import xgboost as xgb

        self.path = Path(path)
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(self.path))
        meta_path = self.path.with_name("meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get("features", FEATURE_NAMES) != FEATURE_NAMES:
            raise RuntimeError("Reranker was trained on a different feature set; retrain it.")
        self.threshold = meta.get("threshold")  # best-F1 threshold found on validation data
        self.name = f"xgboost ({self.path})"

    def predict(self, features: np.ndarray) -> np.ndarray:
        if len(features) == 0:
            return np.zeros(0)
        return self.model.predict_proba(features)[:, 1]


class HeuristicReranker:
    """Hand-set logistic weights, used until an XGBoost model has been trained.

    A size or model-code conflict (-1) outweighs high text similarity: "Juice 500ml" is not "Juice 1L".
    """

    name = "heuristic"
    threshold = None
    WEIGHTS = {
        "cosine": 6.0, "title_token_jaccard": 2.0, "title_char3_jaccard": 1.5, "text_token_jaccard": 1.0,
        "brand_match": 1.0, "category_match": 0.5, "quantity_match": 5.0, "model_code_match": 4.0,
        "number_jaccard": 1.0, "length_ratio": 0.3, "price_ratio": 0.5,
    }
    BIAS = -7.0

    def predict(self, features: np.ndarray) -> np.ndarray:
        if len(features) == 0:
            return np.zeros(0)
        weights = np.array([self.WEIGHTS[n] for n in FEATURE_NAMES], dtype=np.float32)
        return 1 / (1 + np.exp(-(features @ weights + self.BIAS)))


def load_reranker(path: Path):
    return XGBReranker(path) if Path(path).exists() else HeuristicReranker()
