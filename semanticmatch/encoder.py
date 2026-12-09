"""Bi-encoders: Sentence Transformers for real use, a hashing encoder for tests."""
import hashlib

import numpy as np

from .normalize import char_ngrams, tokens


class SentenceEncoder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device="cpu")
        self.name = model
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class HashingEncoder:
    """Hashed word + character-trigram features. No download; captures spelling, not meaning."""

    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.md5(feature.encode()).digest()[:4], "little") % self.dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in tokens(text):
                out[row, self._bucket("w:" + feature)] += 2.0
            for feature in char_ngrams(text):
                out[row, self._bucket("c:" + feature)] += 0.5
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def load_encoder(name: str):
    return HashingEncoder() if name == "hashing" else SentenceEncoder(name)
