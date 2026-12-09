"""Train the XGBoost match reranker on pair features.

    python -m training.train_reranker --train data/synthetic/pairs_train.jsonl \
        --val data/synthetic/pairs_val.jsonl --encoder models/biencoder --out models/reranker

Training rows = the labelled pairs plus, for every left-side product, the top retrieved catalog
items that are not its match (realistic negatives: exactly what the reranker sees at serving time).
The decision threshold that maximises F1 on validation is saved next to the model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from semanticmatch.encoder import load_encoder
from semanticmatch.features import FEATURE_NAMES, pair_features
from semanticmatch.normalize import normalize
from training.common import load_pairs, setup_mlflow


def build_rows(pairs, encoder, retrieved_negatives: int):
    left = {a.id: a for a, _, _ in pairs}
    right = {b.id: b for _, b, _ in pairs}
    vec = {}
    texts = [(pid, p) for pid, p in {**left, **right}.items()]
    for (pid, _), v in zip(texts, encoder.encode([normalize(p.text()) for _, p in texts])):
        vec[pid] = v
    labelled = {(a.id, b.id): y for a, b, y in pairs}
    positives = {a.id: b.id for a, b, y in pairs if y == 1}

    rows = dict(labelled)
    if retrieved_negatives:
        right_ids = list(right)
        matrix = np.stack([vec[i] for i in right_ids])
        for a_id in left:
            order = np.argsort(-(matrix @ vec[a_id]))
            added = 0
            for j in order:
                b_id = right_ids[j]
                if b_id != positives.get(a_id) and (a_id, b_id) not in rows:
                    rows[(a_id, b_id)] = 0
                    added += 1
                    if added >= retrieved_negatives:
                        break
    X = np.stack([pair_features(left[a], right[b], float(vec[a] @ vec[b])) for a, b in rows])
    y = np.array(list(rows.values()))
    return X, y


def best_threshold(y_true, probs) -> tuple[float, float]:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, probs >= t) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--out", type=Path, default=Path("models/reranker"))
    parser.add_argument("--retrieved-negatives", type=int, default=5)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()

    import xgboost as xgb
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    encoder = load_encoder(args.encoder)
    X_train, y_train = build_rows(load_pairs(args.train), encoder, args.retrieved_negatives)
    X_val, y_val = build_rows(load_pairs(args.val), encoder, args.retrieved_negatives)
    print(f"train rows {len(y_train)} ({y_train.mean():.1%} positive), val rows {len(y_val)}")

    mlflow = setup_mlflow("reranker")
    with mlflow.start_run():
        params = dict(n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.learning_rate,
                      subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", n_jobs=8,
                      scale_pos_weight=float((y_train == 0).sum() / max((y_train == 1).sum(), 1)))
        mlflow.log_params({**params, "encoder": args.encoder, "retrieved_negatives": args.retrieved_negatives})
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        probs = model.predict_proba(X_val)[:, 1]
        threshold, f1 = best_threshold(y_val, probs)
        preds = probs >= threshold
        metrics = {"val_f1": f1, "val_precision": float(precision_score(y_val, preds)),
                   "val_recall": float(recall_score(y_val, preds)), "val_auc": float(roc_auc_score(y_val, probs)),
                   "val_f1_at_0.5": float(f1_score(y_val, probs >= 0.5)), "threshold": threshold}
        mlflow.log_metrics(metrics)

        args.out.mkdir(parents=True, exist_ok=True)
        model.save_model(str(args.out / "model.json"))
        importance = dict(zip(FEATURE_NAMES, map(float, model.feature_importances_)))
        meta = {"features": FEATURE_NAMES, "threshold": threshold, "encoder": args.encoder, "metrics": metrics,
                "feature_importance": importance}
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
        mlflow.log_artifacts(str(args.out), artifact_path="reranker")
        print(json.dumps(metrics, indent=2))
        print("feature importance:", {k: round(v, 3) for k, v in sorted(importance.items(), key=lambda x: -x[1])})


if __name__ == "__main__":
    main()
