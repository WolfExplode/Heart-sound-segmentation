"""Pure-NumPy batched evaluator for schema-validated HistGradientBoosting tree ensembles."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .bundle import validate_feature_schema


def tree_scores(
    features: np.ndarray,
    model: Dict[str, np.ndarray],
    *,
    feature_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Traverse every tree in batches of 512, preserving sklearn accumulation order."""
    if feature_names is not None:
        validate_feature_schema(model, feature_names)
    x = np.asarray(features, dtype=np.float64)
    if len(x) == 0:
        return np.empty(0, dtype=np.float64)
    trees = np.arange(len(model["feature"]))
    missing_left = model.get("missing_left")
    depth = int(np.asarray(model["depth"]).item())
    bias_val = float(np.asarray(model["bias"]).item())
    scores = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 512):
        batch = x[start : start + 512]
        rows = np.arange(len(batch))[:, None]
        node = np.zeros((len(batch), len(trees)), dtype=np.intp)
        for _ in range(depth):
            feat = model["feature"][trees, node]
            val = batch[rows, np.maximum(feat, 0)]
            left = val <= model["threshold"][trees, node]
            if missing_left is not None:
                left = np.where(np.isnan(val), missing_left[trees, node].astype(bool), left)
            child = np.where(left, model["left"][trees, node], model["right"][trees, node])
            node = np.where(feat < 0, node, child)
        bias = np.full(len(batch), bias_val)
        terms = np.column_stack((bias, model["value"][trees, node]))
        scores[start : start + len(batch)] = np.add.accumulate(terms, axis=1)[:, -1]
    return scores
