"""FastAPI service. Encoding runs in worker threads so the event loop stays responsive."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..matcher import SemanticMatcher
from ..schemas import MatchRequest, MatchResponse, Product, RecommendResponse


def create_app(matcher: SemanticMatcher | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.matcher = matcher or await run_in_threadpool(SemanticMatcher)
        yield

    app = FastAPI(title="SemanticMatch", version=__version__, lifespan=lifespan)

    def m(request: Request) -> SemanticMatcher:
        return request.app.state.matcher

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", "version": __version__, "products": len(m(request).catalog),
                "models": m(request).model_info}

    @app.post("/products")
    async def add_products(request: Request, products: list[Product]):
        if not products:
            raise HTTPException(400, "No products given")
        if len(products) > 10_000:
            raise HTTPException(413, "At most 10,000 products per request")
        new = await run_in_threadpool(m(request).add_products, products)
        return {"received": len(products), "new": new, "updated": len(products) - new,
                "catalog_size": len(m(request).catalog)}

    @app.get("/products/{product_id}", response_model=Product)
    async def get_product(request: Request, product_id: str):
        product = m(request).catalog.products.get(product_id)
        if product is None:
            raise HTTPException(404, "Product not found")
        return product

    @app.post("/match", response_model=MatchResponse)
    async def match(request: Request, body: MatchRequest):
        return await run_in_threadpool(m(request).match, body.product.as_product(), body.top_k,
                                       body.exclude_same_supplier)

    @app.get("/recommend/{product_id}", response_model=RecommendResponse)
    async def recommend(request: Request, product_id: str, k: int = Query(10, ge=1, le=50)):
        if product_id not in m(request).catalog.products:
            raise HTTPException(404, "Product not found")
        return await run_in_threadpool(m(request).recommend, product_id, k)

    return app


app = create_app()
