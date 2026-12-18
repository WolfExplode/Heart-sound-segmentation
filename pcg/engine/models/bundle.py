"""Schema-validated pure-NumPy model bundle loader for FrameNet, S1 scorer, and S2 regressor."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent
FRAME_MODEL_PATH = MODELS_DIR / "frame_model.npz"
S1_MODEL_PATH = MODELS_DIR / "s1_scorer.npz"
S2_MODEL_PATH = MODELS_DIR / "s2_regressor.npz"

FRAME_SCHEMA_VERSION = 1
TREE_SCHEMA_VERSION = 1

_FRAME_REQUIRED = frozenset({"schema_version", "frame_rate", "band_hz", "in_w", "in_b", "out_w", "out_b", "dilations"})
_TREE_REQUIRED = frozenset({"schema_version", "feature_names", "feature", "threshold", "left", "right", "value", "bias", "depth"})


def validate_frame_weights(weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Verify exported FrameNet arrays and acoustic metadata."""
    missing = _FRAME_REQUIRED - weights.keys()
    if missing:
        raise ValueError(f"Frame model weights missing required keys: {sorted(missing)}")
    version = int(np.asarray(weights["schema_version"]).item())
    if version != FRAME_SCHEMA_VERSION:
        raise ValueError(f"Unsupported frame model schema_version={version} (expected {FRAME_SCHEMA_VERSION})")
    n_blocks = len(weights["dilations"])
    for i in range(n_blocks):
        for suffix in (f"b{i}_w", f"b{i}_b", f"b{i}_p", f"b{i}_pb"):
            if suffix not in weights:
                raise ValueError(f"Frame model weights missing residual block key {suffix!r}")
    return weights


def validate_tree_model(weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Verify exported HistGradientBoosting arrays, shapes, and explicit feature_names."""
    missing = _TREE_REQUIRED - weights.keys()
    if missing:
        raise ValueError(f"Tree model weights missing required keys: {sorted(missing)}")
    version = int(np.asarray(weights["schema_version"]).item())
    if version != TREE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported tree model schema_version={version} (expected {TREE_SCHEMA_VERSION})")
    names = [str(x) for x in np.asarray(weights["feature_names"]).tolist()]
    if not names or len(set(names)) != len(names):
        raise ValueError("Tree model 'feature_names' must be a non-empty sequence of unique names")
    shape = np.asarray(weights["feature"]).shape
    if len(shape) != 2:
        raise ValueError(f"Tree model 'feature' table must be 2-D, got {shape}")
    for key in ("threshold", "left", "right", "value", "missing_left"):
        if key in weights and np.asarray(weights[key]).shape != shape:
            raise ValueError(f"Tree model {key!r} shape {np.asarray(weights[key]).shape} != {shape}")
    max_feat = int(np.max(weights["feature"]))
    if max_feat >= len(names):
        raise ValueError(f"Tree model references feature index {max_feat}, but only {len(names)} feature_names stored")
    return weights


def validate_feature_schema(model: Dict[str, np.ndarray], expected_names: Sequence[str]) -> None:
    """Assert that a model's stored ``feature_names`` match *expected_names* in exact order."""
    stored = tuple(str(x) for x in np.asarray(model["feature_names"]).tolist())
    expected = tuple(expected_names)
    if stored != expected:
        raise ValueError(
            f"Feature schema mismatch: model expects {len(stored)} columns "
            f"(first 5: {stored[:5]}), extractor produced {len(expected)} columns "
            f"(first 5: {expected[:5]})"
        )


@lru_cache(maxsize=8)
def load_npz(path: Path) -> Optional[Dict[str, np.ndarray]]:
    """Load an .npz archive into plain NumPy arrays (cached by resolved path)."""
    p = Path(path)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


@dataclass(frozen=True)
class ModelBundle:
    """Injectable container of validated pure-NumPy model weights."""

    frame_weights: Optional[Dict[str, np.ndarray]] = None
    s1_model: Optional[Dict[str, np.ndarray]] = None
    s2_model: Optional[Dict[str, np.ndarray]] = None

    def __post_init__(self) -> None:
        if self.frame_weights is not None:
            validate_frame_weights(self.frame_weights)
        if self.s1_model is not None:
            validate_tree_model(self.s1_model)
        if self.s2_model is not None:
            validate_tree_model(self.s2_model)

    @classmethod
    def default(cls) -> "ModelBundle":
        """Load bundled production weights from ``pcg/engine/models/``."""
        return cls(
            frame_weights=load_npz(FRAME_MODEL_PATH),
            s1_model=load_npz(S1_MODEL_PATH),
            s2_model=load_npz(S2_MODEL_PATH),
        )


def models_fingerprint() -> str:
    """Blake2b hash of all bundled ``.npz`` weights in ``pcg/engine/models/``."""
    h = hashlib.blake2b(digest_size=12)
    for p in sorted(MODELS_DIR.glob("*.npz")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()
