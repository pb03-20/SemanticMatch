"""Runtime settings from environment variables (prefix SEMANTICMATCH_)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"SEMANTICMATCH_{name}", default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data/catalog")))
    # A fine-tuned bi-encoder folder (training/train_biencoder.py) or a Hub model name.
    # "hashing" = no model download (tests/demos).
    encoder: str = field(default_factory=lambda: _env("ENCODER", "sentence-transformers/all-MiniLM-L6-v2"))
    # XGBoost reranker (training/train_reranker.py); a heuristic is used if the file is missing.
    reranker_path: Path = field(default_factory=lambda: Path(_env("RERANKER_PATH", "models/reranker/model.json")))
    candidate_k: int = field(default_factory=lambda: int(_env("CANDIDATE_K", "50")))
    match_threshold: float = field(default_factory=lambda: float(_env("MATCH_THRESHOLD", "0.5")))
    torch_threads: int = field(default_factory=lambda: int(_env("TORCH_THREADS", "16")))


def get_settings() -> Settings:
    return Settings()
