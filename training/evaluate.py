"""Evaluate retrieval and ranking against a keyword baseline.

    python -m training.evaluate --pairs data/synthetic/pairs_test.jsonl \
        --encoder models/biencoder --reranker models/reranker/model.json

For every left-side product with a known match, search the catalog (--catalog, plus all right-side
products in the file) for it.
Compares three rankers on Recall@10 and NDCG@10 (one relevant item, so NDCG = 1/log2(rank+1)):
  bm25            keyword matching on normalized text
  biencoder       FAISS cosine search
  biencoder+xgb   top-50 from FAISS reranked by XGBoost match probability
Also reports match F1 on the labelled pairs at the reranker's threshold, and p95 latency per query.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from semanticmatch.catalog import Catalog
from semanticmatch.config import Settings
from semanticmatch.encoder import load_encoder
from semanticmatch.matcher import SemanticMatcher
from semanticmatch.normalize import tokens
from semanticmatch.reranker import load_reranker
from training.common import load_pairs


def ndcg_recall(ranks: list[int | None], k: int = 10) -> dict:
    found = [r for r in ranks if r is not None and r <= k]
    return {"recall@10": round(len(found) / len(ranks), 4),
            "ndcg@10": round(float(np.mean([1 / np.log2(r + 1) if r and r <= k else 0.0 for r in ranks])), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--reranker", type=Path, default=Path("models/reranker/model.json"))
    parser.add_argument("--catalog", type=Path, help="JSONL of all catalog products (distractors); "
                        "default: only the right-hand products in --pairs")
    parser.add_argument("--out", type=Path, default=Path("output/eval_report.json"))
    args = parser.parse_args()

    from sklearn.metrics import f1_score

    pairs = load_pairs(args.pairs)
    queries = [(a, b) for a, b, y in pairs if y == 1]
    catalog_products = {b.id: b for _, b, _ in pairs}
    if args.catalog:
        from training.common import read_jsonl
        from semanticmatch.schemas import Product

        catalog_products.update({r["id"]: Product(**r) for r in read_jsonl(args.catalog)})
    catalog_products = list(catalog_products.values())

    settings = Settings()
    settings.data_dir = None
    matcher = SemanticMatcher(settings, encoder=load_encoder(args.encoder), reranker=load_reranker(args.reranker))
    matcher.catalog = Catalog(matcher.catalog.encoder, None)
    matcher.catalog.add(catalog_products)
    ids = [p.id for p in catalog_products]

    bm25 = BM25Okapi([tokens(p.text()) or ["_"] for p in catalog_products])
    ranks = {"bm25": [], "biencoder": [], "biencoder+xgb": []}
    latencies = []
    for query, target in queries:
        order = np.argsort(-bm25.get_scores(tokens(query.text()) or ["_"]))
        ranks["bm25"].append(next((i + 1 for i, j in enumerate(order[:50]) if ids[j] == target.id), None))

        started = time.perf_counter()
        vector = matcher.catalog.embed([query])[0]
        hits = matcher.catalog.search(vector, settings.candidate_k)
        ranked = matcher._rank(query, hits)
        latencies.append((time.perf_counter() - started) * 1000)
        ranks["biencoder"].append(next((i + 1 for i, (p, _) in enumerate(hits) if p.id == target.id), None))
        ranks["biencoder+xgb"].append(next((i + 1 for i, c in enumerate(ranked) if c.product.id == target.id), None))

    from semanticmatch.features import pair_features

    everything = {**{a.id: a for a, _, _ in pairs}, **{b.id: b for _, b, _ in pairs}}
    vecs = dict(zip(everything, matcher.catalog.embed(list(everything.values()))))
    X = np.stack([pair_features(a, b, float(vecs[a.id] @ vecs[b.id])) for a, b, _ in pairs])
    y = np.array([label for _, _, label in pairs])
    probs = matcher.reranker.predict(X)

    report = {name: ndcg_recall(r) for name, r in ranks.items()}
    base = report["bm25"]["ndcg@10"]
    report["ndcg_gain_vs_bm25"] = round((report["biencoder+xgb"]["ndcg@10"] - base) / base, 4) if base else None
    report["pair_f1"] = round(float(f1_score(y, probs >= matcher.threshold)), 4)
    report["threshold"] = round(matcher.threshold, 3)
    report["latency_ms_p50"] = round(float(np.percentile(latencies, 50)), 1)
    report["latency_ms_p95"] = round(float(np.percentile(latencies, 95)), 1)
    report["queries"], report["catalog_size"] = len(queries), len(catalog_products)
    report["models"] = matcher.model_info
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
