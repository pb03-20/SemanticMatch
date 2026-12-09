"""Matching service: bi-encoder + FAISS retrieval, XGBoost reranking, recommendations."""
import threading
import time

import numpy as np

from .catalog import Catalog
from .config import Settings, get_settings
from .encoder import load_encoder
from .features import FEATURE_NAMES, pair_features
from .reranker import load_reranker
from .schemas import Candidate, MatchResponse, Product, Recommendation, RecommendResponse


def _limit_threads(n: int) -> None:
    """On a busy shared CPU, fewer torch threads is much faster than one per core."""
    if n > 0:
        try:
            import torch

            torch.set_num_threads(n)
        except ImportError:
            pass


class SemanticMatcher:
    def __init__(self, settings: Settings | None = None, encoder=None, reranker=None):
        self.settings = s = settings or get_settings()
        _limit_threads(s.torch_threads)
        self.catalog = Catalog(encoder or load_encoder(s.encoder), s.data_dir)
        self.catalog.load()
        self.reranker = reranker or load_reranker(s.reranker_path)
        # A trained reranker carries its own best-F1 threshold unless one is set explicitly.
        self.threshold = getattr(self.reranker, "threshold", None) or s.match_threshold
        self._lock = threading.Lock()

    @property
    def model_info(self) -> dict[str, str]:
        return {"encoder": self.catalog.encoder.name, "reranker": self.reranker.name,
                "match_threshold": f"{self.threshold:.3f}"}

    def add_products(self, products: list[Product]) -> int:
        with self._lock:
            return self.catalog.add(products)

    def _rank(self, query: Product, hits: list[tuple[Product, float]]) -> list[Candidate]:
        if not hits:
            return []
        features = np.stack([pair_features(query, p, cos) for p, cos in hits])
        probs = self.reranker.predict(features)
        candidates = [
            Candidate(product=p, retrieval_score=round(cos, 4), match_probability=round(float(prob), 4),
                      is_match=bool(prob >= self.threshold),
                      features={n: round(float(v), 4) for n, v in zip(FEATURE_NAMES, f)})
            for (p, cos), prob, f in zip(hits, probs, features)
        ]
        return sorted(candidates, key=lambda c: -c.match_probability)

    def match(self, query: Product, top_k: int = 10, exclude_same_supplier: bool = True,
              vector: np.ndarray | None = None) -> MatchResponse:
        timings = {}
        t = time.perf_counter()
        vector = self.catalog.embed([query])[0] if vector is None else vector
        timings["encode"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        exclude = {query.id} if query.id in self.catalog.products else set()
        hits = self.catalog.search(vector, self.settings.candidate_k, exclude)
        if exclude_same_supplier and query.supplier:
            hits = [(p, s) for p, s in hits if p.supplier != query.supplier]
        timings["retrieve"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        ranked = self._rank(query, hits)[:top_k]
        timings["rerank"] = (time.perf_counter() - t) * 1000
        best = ranked[0] if ranked and ranked[0].is_match else None
        return MatchResponse(query=query, candidates=ranked, best_match=best,
                             timings_ms={k: round(v, 1) for k, v in timings.items()})

    def recommend(self, product_id: str, k: int = 10) -> RecommendResponse:
        """Same item from other suppliers, plus similar-but-different products."""
        product = self.catalog.products[product_id]
        vector = self.catalog.vector_of(product_id)
        ranked = self._rank(product, self.catalog.search(vector, self.settings.candidate_k, {product_id}))
        offers = [c for c in ranked if c.is_match and c.product.supplier != product.supplier]
        same = {c.product.id for c in ranked if c.is_match}
        similar = sorted((c for c in ranked if c.product.id not in same), key=lambda c: -c.retrieval_score)[:k]
        return RecommendResponse(
            product_id=product_id,
            same_product_offers=offers[:k],
            similar_products=[Recommendation(product=c.product, similarity=c.retrieval_score) for c in similar],
        )
