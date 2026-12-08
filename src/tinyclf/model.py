import json
from pathlib import Path

import numpy as np
import xgboost
from xgboost import XGBClassifier

from tinyclf.features import FEATURE_NAMES

MODEL_FILE = "model.json"
METADATA_FILE = "metadata.json"


def train(X: np.ndarray, y: np.ndarray, seed: int = 0) -> XGBClassifier:
    """Fit a small gradient-boosted tree model"""
    if X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {X.shape[1]}")
    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        tree_method="hist",
        random_state=seed,
        n_jobs=1, 
    )
    model.fit(X, y)
    return model


def predict_proba(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Probability that each sample is malicious (class 1)."""
    return model.predict_proba(X)[:, 1]


def save(model: XGBClassifier, out_dir, metadata: dict | None = None) -> Path:
    """Write model.json and metadata.json into out_dir; return the directory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(out_dir / MODEL_FILE)
    full_metadata = {
        **(metadata or {}),
        "feature_names": FEATURE_NAMES,
        "xgboost_version": xgboost.__version__,
        "numpy_version": np.__version__
    }
    (out_dir / METADATA_FILE).write_text(json.dumps(full_metadata, indent=2))
    return out_dir


def load(out_dir) -> tuple[XGBClassifier, dict]:
    """Load a model saved by save(); refuse it if its feature order differs from ours."""
    out_dir = Path(out_dir)
    metadata = json.loads((out_dir / METADATA_FILE).read_text())
    if metadata.get("feature_names") != FEATURE_NAMES:
        raise ValueError("model was trained with a different feature order")
    model = XGBClassifier()
    model.load_model(out_dir / MODEL_FILE)
    return model, metadata