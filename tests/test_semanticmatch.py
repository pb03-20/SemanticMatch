import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from semanticmatch.api.main import create_app
from semanticmatch.config import Settings
from semanticmatch.encoder import HashingEncoder
from semanticmatch.features import FEATURE_NAMES, pair_features
from semanticmatch.matcher import SemanticMatcher
from semanticmatch.normalize import model_codes, normalize, quantities
from semanticmatch.reranker import HeuristicReranker
from semanticmatch.schemas import Product

CATALOG = [
    Product(id="A1", supplier="a", brand="Zentro", category="beverages", title="Zentro Orange Juice 1000ml"),
    Product(id="A2", supplier="a", brand="Zentro", category="beverages", title="Zentro Orange Juice 500ml"),
    Product(id="A3", supplier="a", brand="Zentro", category="beverages", title="Zentro Apple Juice 1000ml"),
    Product(id="A4", supplier="a", brand="Orbix", category="electronics", title="Orbix Wireless Headphones Black WH-1000X"),
    Product(id="A5", supplier="a", brand="Orbix", category="electronics", title="Orbix Wireless Headphones Black WH-2000X"),
    Product(id="A6", supplier="a", brand="Kivora", category="snacks", title="Kivora Salted Potato Chips 150g"),
]


def test_normalize_units_and_abbreviations():
    assert normalize("Zentro OJ 0.5 L Blk & Wht") == "zentro oj 500ml black and white"
    assert quantities("1 kg pack of 6 pcs") == {"g": {"1000"}, "pcs": {"6"}}
    assert model_codes("Orbix WH-1000XM4 headphones 500ml") == {"wh1000xm4"}


def test_features_detect_size_and_model_conflicts():
    a = Product(id="x", title="Zentro Orange Juice 1 L")
    f_same = dict(zip(FEATURE_NAMES, pair_features(a, CATALOG[0], 0.9)))
    f_diff = dict(zip(FEATURE_NAMES, pair_features(a, CATALOG[1], 0.9)))
    assert f_same["quantity_match"] == 1.0 and f_diff["quantity_match"] == -1.0
    b = Product(id="y", title="Orbix Wrls Headset Blk Model WH1000X")
    assert dict(zip(FEATURE_NAMES, pair_features(b, CATALOG[3], 0.9)))["model_code_match"] == 1.0
    assert dict(zip(FEATURE_NAMES, pair_features(b, CATALOG[4], 0.9)))["model_code_match"] == -1.0


@pytest.fixture
def matcher(tmp_path):
    s = Settings()
    s.data_dir, s.torch_threads = tmp_path / "catalog", 0
    m = SemanticMatcher(s, encoder=HashingEncoder(), reranker=HeuristicReranker())
    m.add_products(CATALOG)
    return m


def test_match_prefers_same_size_and_model(matcher):
    juice = matcher.match(Product(id="q1", supplier="b", title="ZENTRO Orange Juice 1 Litre"), top_k=3)
    assert juice.candidates[0].product.id == "A1" and juice.best_match.product.id == "A1"
    phones = matcher.match(Product(id="q2", supplier="b", title="Orbix Wrls Headset Blk Model WH1000X"), top_k=3)
    assert phones.candidates[0].product.id == "A4"
    assert phones.candidates[0].match_probability > phones.candidates[1].match_probability


def test_match_excludes_same_supplier(matcher):
    result = matcher.match(Product(id="q", supplier="a", title="Zentro Orange Juice 1000ml"))
    assert result.candidates == []
    result = matcher.match(Product(id="q", supplier="a", title="Zentro Orange Juice 1000ml"), exclude_same_supplier=False)
    assert result.candidates[0].product.id == "A1"


def test_catalog_persists_and_upserts(matcher):
    again = SemanticMatcher(matcher.settings, encoder=HashingEncoder(), reranker=HeuristicReranker())
    assert len(again.catalog) == len(CATALOG)
    new = again.add_products([CATALOG[0].model_copy(update={"title": "Zentro Orange Juice 1000ml Bottle"}),
                              Product(id="B1", supplier="b", title="Zentro Orange Juice 1 L")])
    assert new == 1 and len(again.catalog) == len(CATALOG) + 1
    assert again.catalog.products["A1"].title.endswith("Bottle")


def test_recommend_splits_offers_from_similar(matcher):
    matcher.add_products([Product(id="B1", supplier="b", brand="Zentro", category="beverages",
                                  title="Zentro Orange Juice 1 L")])
    rec = matcher.recommend("A1", k=5)
    assert [c.product.id for c in rec.same_product_offers] == ["B1"]
    similar = [r.product.id for r in rec.similar_products]
    assert "A2" in similar and "B1" not in similar and "A1" not in similar


def test_synthetic_generator_and_xgboost_reranker(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts" / "make_synthetic_data.py"), "--products", "120",
                    "--out", str(tmp_path / "syn")], check=True, capture_output=True)
    rows = [json.loads(line) for line in (tmp_path / "syn" / "pairs_train.jsonl").read_text().splitlines()]
    assert {r["label"] for r in rows} == {0, 1}

    xgb = pytest.importorskip("xgboost")
    from semanticmatch.reranker import XGBReranker

    rng = np.random.default_rng(0)
    X = rng.random((200, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, 0] > 0.5).astype(int)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3)
    model.fit(X, y)
    (tmp_path / "rr").mkdir()
    model.save_model(str(tmp_path / "rr" / "model.json"))
    (tmp_path / "rr" / "meta.json").write_text(json.dumps({"features": FEATURE_NAMES, "threshold": 0.4}))
    reranker = XGBReranker(tmp_path / "rr" / "model.json")
    assert reranker.threshold == 0.4 and reranker.predict(X[:5]).shape == (5,)


def test_api(matcher):
    with TestClient(create_app(matcher)) as client:
        assert client.get("/health").json()["products"] == len(CATALOG)
        added = client.post("/products", json=[{"id": "B9", "supplier": "b", "title": "Kivora Chips Salted 150 g"}])
        assert added.json() == {"received": 1, "new": 1, "updated": 0, "catalog_size": len(CATALOG) + 1}
        body = client.post("/match", json={"product": {"title": "Kivora Salted Potato Chips 150 gm", "supplier": "c"},
                                           "top_k": 3}).json()
        assert body["candidates"][0]["product"]["id"] in {"A6", "B9"} and "features" in body["candidates"][0]
        assert client.get("/products/A1").json()["title"] == CATALOG[0].title
        assert client.get("/products/nope").status_code == 404
        assert client.get("/recommend/A1?k=3").status_code == 200
        assert client.get("/recommend/nope").status_code == 404
        assert client.post("/products", json=[]).status_code == 400
