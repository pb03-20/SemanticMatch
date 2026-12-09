"""Pairwise features for the XGBoost reranker.

Signals: -1 = conflicting, 0 = unknown, 1 = agreeing, so missing data is not
mistaken for disagreement.
"""
import numpy as np

from .normalize import char_ngrams, model_codes, normalize, numbers, quantities, tokens
from .schemas import Product

FEATURE_NAMES = [
    "cosine",
    "title_token_jaccard",
    "title_char3_jaccard",
    "text_token_jaccard",
    "brand_match",
    "category_match",
    "quantity_match",
    "model_code_match",
    "number_jaccard",
    "length_ratio",
    "price_ratio",
]


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _same(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    return 1.0 if normalize(a) == normalize(b) else -1.0


def _quantity_match(a: str, b: str) -> float:
    qa, qb = quantities(a), quantities(b)
    shared_units = set(qa) & set(qb)
    if not shared_units:
        return 0.0
    # Any unit present on both sides with no common value is a conflict (500ml vs 1000ml).
    return -1.0 if any(not (qa[u] & qb[u]) for u in shared_units) else 1.0


def _code_match(a: str, b: str) -> float:
    ca, cb = model_codes(a), model_codes(b)
    if not ca or not cb:
        return 0.0
    return 1.0 if ca & cb else -1.0


def pair_features(a: Product, b: Product, cosine: float) -> np.ndarray:
    ta, tb = a.text(), b.text()
    la, lb = len(tokens(ta)), len(tokens(tb))
    price = 0.0
    if a.price and b.price and a.price > 0 and b.price > 0:
        price = min(a.price, b.price) / max(a.price, b.price)
    return np.array([
        cosine,
        _jaccard(set(tokens(a.title)), set(tokens(b.title))),
        _jaccard(char_ngrams(a.title), char_ngrams(b.title)),
        _jaccard(set(tokens(ta)), set(tokens(tb))),
        _same(a.brand, b.brand),
        _same(a.category, b.category),
        _quantity_match(ta, tb),
        _code_match(ta, tb),
        _jaccard(numbers(ta), numbers(tb)),
        min(la, lb) / max(la, lb) if la and lb else 0.0,
        price,
    ], dtype=np.float32)
