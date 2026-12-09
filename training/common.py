"""Shared helpers for training and evaluation."""
import json
import os
from pathlib import Path

from semanticmatch.schemas import Product

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_pairs(path: Path) -> list[tuple[Product, Product, int]]:
    return [(Product(**r["left"]), Product(**r["right"]), int(r["label"])) for r in read_jsonl(path)]


def setup_mlflow(experiment: str):
    """Local MLflow tracking under ./mlruns unless MLFLOW_TRACKING_URI says otherwise."""
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}"))
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_experiment(experiment)
    return mlflow
