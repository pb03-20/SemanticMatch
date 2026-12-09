"""Product catalog with a FAISS vector index, persisted to a folder."""
import json
from pathlib import Path

import numpy as np

from .normalize import normalize
from .schemas import Product


class Catalog:
    def __init__(self, encoder, data_dir: Path | None = None):
        self.encoder = encoder
        self.data_dir = Path(data_dir) if data_dir else None
        self.products: dict[str, Product] = {}
        self.ids: list[str] = []
        self.vectors = np.zeros((0, encoder.dim), dtype=np.float32)
        self._faiss = None

    def __len__(self) -> int:
        return len(self.ids)

    def embed(self, products: list[Product]) -> np.ndarray:
        return self.encoder.encode([normalize(p.text()) for p in products])

    def add(self, products: list[Product]) -> int:
        """Insert or replace products. Returns how many were new."""
        if not products:
            return 0
        vectors = self.embed(products)
        position = {pid: i for i, pid in enumerate(self.ids)}
        new = 0
        rows = [self.vectors]
        for product, vector in zip(products, vectors):
            if product.id in position:
                self.vectors[position[product.id]] = vector  # replace in place
            else:
                position[product.id] = len(self.ids)
                self.ids.append(product.id)
                rows.append(vector[None, :])
                new += 1
            self.products[product.id] = product
        self.vectors = np.vstack(rows).astype(np.float32)
        self._rebuild()
        self.save()
        return new

    def _rebuild(self) -> None:
        try:
            import faiss

            self._faiss = faiss.IndexFlatIP(self.encoder.dim)  # cosine: vectors are normalized
            if len(self.vectors):
                self._faiss.add(self.vectors)
        except ImportError:
            self._faiss = None  # numpy fallback

    def search(self, vector: np.ndarray, k: int, exclude: set[str] | None = None) -> list[tuple[Product, float]]:
        if not self.ids:
            return []
        exclude = exclude or set()
        want = min(len(self.ids), k + len(exclude))
        if self._faiss is not None:
            scores, idx = self._faiss.search(vector[None, :].astype(np.float32), want)
            pairs = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        else:
            sims = self.vectors @ vector
            order = np.argsort(-sims)[:want]
            pairs = [(int(i), float(sims[i])) for i in order]
        hits = [(self.products[self.ids[i]], s) for i, s in pairs if self.ids[i] not in exclude]
        return hits[:k]

    def vector_of(self, product_id: str) -> np.ndarray:
        return self.vectors[self.ids.index(product_id)]

    # ---------- persistence ----------
    def save(self) -> None:
        if not self.data_dir:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.data_dir / "vectors.npy", self.vectors)
        with (self.data_dir / "products.jsonl").open("w") as fh:
            for pid in self.ids:
                fh.write(self.products[pid].model_dump_json() + "\n")
        (self.data_dir / "meta.json").write_text(json.dumps({"encoder": self.encoder.name, "count": len(self.ids)}))

    def load(self) -> bool:
        meta_path = self.data_dir / "meta.json" if self.data_dir else None
        if not meta_path or not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text())
        products = [Product.model_validate_json(line)
                    for line in (self.data_dir / "products.jsonl").read_text().splitlines() if line.strip()]
        if meta["encoder"] != self.encoder.name:
            # Different encoder: keep the products, re-embed them.
            self.add(products)
            return True
        self.products = {p.id: p for p in products}
        self.ids = [p.id for p in products]
        self.vectors = np.load(self.data_dir / "vectors.npy")
        self._rebuild()
        return True
