"""Fine-tune the bi-encoder with contrastive learning and hard-negative mining.

    python -m training.train_biencoder --train data/synthetic/pairs_train.jsonl \
        --val data/synthetic/pairs_val.jsonl --out models/biencoder

Loss: MultipleNegativesRankingLoss on (anchor, positive, hard negative) triplets: every other
item in the batch is an extra negative. Hard negatives are mined with the starting model: for each
anchor, the most similar catalog product that is NOT its match (plus labelled negatives, if any).
"""
import argparse
import random
from pathlib import Path

import numpy as np

from semanticmatch.normalize import normalize
from training.common import load_pairs, setup_mlflow


def recall_at_k(model, pairs, k: int = 10) -> float:
    """Each positive pair's left side must find its right side among the top k of all right-side products."""
    positives = [(a, b) for a, b, y in pairs if y == 1]
    catalog = {b.id: b for _, b, _ in pairs}
    ids = list(catalog)
    cat_vecs = model.encode([normalize(catalog[i].text()) for i in ids], normalize_embeddings=True)
    q_vecs = model.encode([normalize(a.text()) for a, _ in positives], normalize_embeddings=True)
    top = np.argsort(-(q_vecs @ cat_vecs.T), axis=1)[:, :k]
    return float(np.mean([ids.index(b.id) in row for (_, b), row in zip(positives, top)]))


def mine_triplets(model, pairs, rng: random.Random) -> list[tuple[str, str, str]]:
    positives = [(a, b) for a, b, y in pairs if y == 1]
    labelled_neg: dict[str, list] = {}
    for a, b, y in pairs:
        if y == 0:
            labelled_neg.setdefault(a.id, []).append(b)
    catalog = {b.id: b for _, b, _ in pairs}
    ids = list(catalog)
    cat_vecs = model.encode([normalize(catalog[i].text()) for i in ids], normalize_embeddings=True)
    q_vecs = model.encode([normalize(a.text()) for a, _ in positives], normalize_embeddings=True)
    sims = q_vecs @ cat_vecs.T
    triplets = []
    for row, (a, b) in enumerate(positives):
        mined = next(ids[j] for j in np.argsort(-sims[row]) if ids[j] != b.id)
        options = [catalog[mined]] + labelled_neg.get(a.id, [])
        for neg in {o.id: o for o in options}.values():
            triplets.append((normalize(a.text()), normalize(b.text()), normalize(neg.text())))
    rng.shuffle(triplets)
    return triplets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("models/biencoder"))
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
    from sentence_transformers.training_args import BatchSamplers, SentenceTransformerTrainingArguments

    torch.set_num_threads(16)
    rng = random.Random(args.seed)
    train_pairs, val_pairs = load_pairs(args.train), load_pairs(args.val)
    model = SentenceTransformer(args.base_model, device="cpu")

    mlflow = setup_mlflow("biencoder")
    with mlflow.start_run():
        mlflow.log_params({k: str(v) for k, v in vars(args).items()})
        base_recall = recall_at_k(model, val_pairs)
        triplets = mine_triplets(model, train_pairs, rng)
        dataset = Dataset.from_dict({"anchor": [t[0] for t in triplets], "positive": [t[1] for t in triplets],
                                     "negative": [t[2] for t in triplets]})
        print(f"base Recall@10 on val: {base_recall:.3f}; training on {len(triplets)} triplets")

        training_args = SentenceTransformerTrainingArguments(
            output_dir=str(args.out / "checkpoints"), num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size, learning_rate=args.lr, warmup_ratio=0.1,
            batch_sampler=BatchSamplers.NO_DUPLICATES,  # duplicates would be false in-batch negatives
            save_strategy="no", logging_steps=20, report_to="none", seed=args.seed, use_cpu=True,
        )
        trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=dataset,
                                             loss=losses.MultipleNegativesRankingLoss(model))
        result = trainer.train()

        tuned_recall = recall_at_k(model, val_pairs)
        model.save(str(args.out))
        mlflow.log_metrics({"val_recall_at_10_base": base_recall, "val_recall_at_10": tuned_recall,
                            "train_loss": float(result.training_loss), "triplets": len(triplets)})
        mlflow.set_tag("model_dir", str(args.out.resolve()))  # weights stay on disk; too large to copy per run
        print(f"val Recall@10: base {base_recall:.3f} -> fine-tuned {tuned_recall:.3f}. Saved to {args.out}")


if __name__ == "__main__":
    main()
