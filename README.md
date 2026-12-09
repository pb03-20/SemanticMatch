# SemanticMatch

ML-powered product matching and recommendation engine. SemanticMatch recognises the same product across
suppliers even when titles, units and specs are written differently ("Zentro Wrls Headset Blk Model
AB1234" vs "Zentro Wireless Headphones Black AB-1234"), and recommends similar products.

**Stack:** Python · PyTorch · Sentence Transformers · FAISS · XGBoost · MLflow · FastAPI · Docker

> Status: basic version. Training, tracking, evaluation and serving all run end to end. It has only been
> trained and evaluated on generated (synthetic) data; the accuracy targets below are not yet measured.

## How it works

```
product (title, brand, category, description, attributes, price)
  -> normalize        units ("0.5 L" -> 500ml, "1 kg" -> 1000g), abbreviations (Blk -> black, Wrls -> wireless),
                      model codes (WH-1000XM4 == WH1000XM4)
  -> bi-encoder       Sentence Transformer embedding (fine-tuned with contrastive learning + hard negatives)
  -> FAISS            top-50 nearest catalog products (cosine)
  -> pair features    cosine, title/text overlap, character trigrams, brand / category agreement,
                      size conflict, model-code conflict, number overlap, length and price ratio
  -> XGBoost          match probability per candidate; threshold chosen for best F1 on validation
  -> matches + ranked candidates (with the features behind each score)
```

Recommendations for a catalog product return two lists: **the same item from other suppliers** (reranker
says match) and **similar products** (close in embedding space but not the same item).

Without trained models the service still works: it uses the pretrained `all-MiniLM-L6-v2` encoder and a
hand-weighted logistic reranker in place of XGBoost.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/products` | add or update catalog products (JSON list) |
| `GET` | `/products/{id}` | fetch one product |
| `POST` | `/match` | `{"product": {...}, "top_k": 10}` -> ranked candidates, match probabilities, best match |
| `GET` | `/recommend/{id}?k=10` | same product from other suppliers + similar products |
| `GET` | `/health` | status, catalog size, loaded models |

Interactive docs at `/docs`. Example:

```bash
curl -X POST localhost:8030/match -H 'content-type: application/json' \
  -d '{"product": {"title": "NEW Veltra Lemon Iced Tea 250 ML Single Pack", "supplier": "supplier-b"}, "top_k": 3}'
```

## Training pipeline

```bash
# 1. data: real labelled pairs, or generate a synthetic two-supplier dataset
python scripts/make_synthetic_data.py --products 800 --out data/synthetic

# 2. bi-encoder: MultipleNegativesRankingLoss on (anchor, positive, hard negative) triplets;
#    hard negatives mined with the starting model (most similar non-matching product)
python -m training.train_biencoder --train data/synthetic/pairs_train.jsonl --val data/synthetic/pairs_val.jsonl \
  --out models/biencoder

# 3. XGBoost reranker on pair features (labelled pairs + retrieved non-matches)
python -m training.train_reranker --train data/synthetic/pairs_train.jsonl --val data/synthetic/pairs_val.jsonl \
  --encoder models/biencoder --out models/reranker

# 4. evaluate vs a BM25 keyword baseline: Recall@10, NDCG@10, pair F1, latency
python -m training.evaluate --pairs data/synthetic/pairs_test.jsonl --catalog data/synthetic/catalog_a.jsonl \
  --encoder models/biencoder --reranker models/reranker/model.json
```

Pair format (JSONL): `{"left": {product}, "right": {product}, "label": 1 | 0}`.

Every training run is tracked in **MLflow** (parameters, metrics, reranker artifacts) under `./mlruns`.
Browse with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`, or
`docker compose --profile tracking up mlflow`.

### Results so far (synthetic data only)

800 generated products, held-out test split of 120 supplier-B offers searched against the full 800-product
catalog, CPU only:

| | Recall@10 | NDCG@10 |
|---|---|---|
| BM25 keyword baseline | 1.000 | 0.949 |
| pretrained bi-encoder | 1.000 | 0.991 |
| fine-tuned bi-encoder + XGBoost | 1.000 | 1.000 |

Pair F1 1.0, about 50 ms per match query (p95). The synthetic rewordings are too easy for these numbers to mean
anything about real catalogs; they show the pipeline works. An early version of the generator leaked the
answer through price (matches always had near-identical prices) and XGBoost learned that shortcut; the
generator now prices sibling products alike so that cannot happen.

### Targets (not yet measured)

- 93% matching F1 and 96% Recall@10 on 20,000+ real labelled product pairs
- 25% higher NDCG@10 than keyword matching

## Running it

### Docker

```bash
docker compose up --build                       # API on :8000, mounts ./models if trained
docker compose --profile tracking up mlflow     # MLflow UI on :5000
```

### Without Docker

Everything (Python, packages, model downloads, caches) stays inside the project folder.

```bash
mkdir -p .local && curl -sSfL https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-unknown-linux-musl.tar.gz | tar -xz -C .local
source .local/env.sh
uv python install 3.10 && uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -e ".[ml,train,dev]"
./run.sh                         # http://127.0.0.1:8030/docs; uses models/ if trained
```

### CLI

```bash
semanticmatch load data/synthetic/catalog_a.jsonl
semanticmatch match "NEW Veltra Lemon Iced Tea 250 ML"
semanticmatch match-file data/synthetic/offers_b.jsonl -o output/matches.jsonl
```

## Configuration

Environment variables (prefix `SEMANTICMATCH_`), defaults in `semanticmatch/config.py`:

| Variable | Default | Meaning |
|---|---|---|
| `ENCODER` | `sentence-transformers/all-MiniLM-L6-v2` | Hub model or fine-tuned folder; `hashing` = no model |
| `RERANKER_PATH` | `models/reranker/model.json` | XGBoost model; heuristic if missing |
| `DATA_DIR` | `data/catalog` | catalog products + vectors |
| `CANDIDATE_K` | `50` | FAISS candidates passed to the reranker |
| `MATCH_THRESHOLD` | `0.5` | used only when the reranker has no trained threshold |
| `TORCH_THREADS` | `16` | fewer threads is faster on a busy shared CPU |

## Tests

```bash
pytest     # 8 tests; no model downloads (hashing encoder, heuristic reranker, tiny XGBoost model)
```

## Known limitations

- Trained and evaluated only on synthetic data; real supplier feeds are much noisier.
- The catalog lives in files (JSONL + vectors) and FAISS `IndexFlatIP` (exact search); millions of products
  would need an IVF/HNSW index and a database.
- A query without a distinguishing attribute (e.g. headphones without a model code) correctly gets no
  confident match when several catalog items fit; it is returned as candidates for review instead.
