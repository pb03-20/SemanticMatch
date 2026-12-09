"""Data models."""
from pydantic import BaseModel, Field


class Product(BaseModel):
    id: str
    title: str = Field(min_length=1)
    supplier: str | None = None
    brand: str | None = None
    category: str | None = None
    description: str = ""
    price: float | None = None
    attributes: dict[str, str] = Field(default_factory=dict)

    def text(self) -> str:
        """Everything the bi-encoder and features look at, in one string."""
        attrs = " ".join(f"{k}: {v}" for k, v in sorted(self.attributes.items()))
        parts = [self.brand or "", self.title, self.category or "", self.description, attrs]
        return " | ".join(p for p in parts if p)


class QueryProduct(BaseModel):
    """A product to match; same as Product but the id is optional."""

    id: str | None = None
    title: str = Field(min_length=1)
    supplier: str | None = None
    brand: str | None = None
    category: str | None = None
    description: str = ""
    price: float | None = None
    attributes: dict[str, str] = Field(default_factory=dict)

    def as_product(self) -> Product:
        return Product(**{**self.model_dump(), "id": self.id or "query"})


class MatchRequest(BaseModel):
    product: QueryProduct
    top_k: int = Field(10, ge=1, le=100)
    exclude_same_supplier: bool = True


class Candidate(BaseModel):
    product: Product
    retrieval_score: float  # bi-encoder cosine similarity
    match_probability: float  # reranker output
    is_match: bool
    features: dict[str, float] = Field(default_factory=dict)


class MatchResponse(BaseModel):
    query: Product
    candidates: list[Candidate]
    best_match: Candidate | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)


class Recommendation(BaseModel):
    product: Product
    similarity: float


class RecommendResponse(BaseModel):
    product_id: str
    same_product_offers: list[Candidate]  # the same item from other suppliers
    similar_products: list[Recommendation]  # related but different items
