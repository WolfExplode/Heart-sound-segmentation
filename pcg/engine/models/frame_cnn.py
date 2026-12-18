"""Pure-NumPy dilated 1-D ConvNet forward pass for 10 ms frame S1/S2 probabilities.

Strictly neural network inference only: spectrogram extraction lives in
``pcg.engine.signal``, candidate peak injection lives in ``pcg.engine.proposals``,
and candidate-level feature pooling lives in ``pcg.engine.detectors.learned.features``.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

import numpy as np

from .bundle import validate_frame_weights

CLASSES = ("other", "S1", "S2")


def _conv1d_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    """Zero-padded 'same' 1-D convolution. ``x``: ``(T, C_in)``, ``weight``: ``(C_out, C_in, K)``."""
    k = weight.shape[2]
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((pad, pad), (0, 0)))
    out = np.broadcast_to(bias, (len(x), len(bias))).astype(np.float32, copy=True)
    for j in range(k):
        out += xp[j * dilation : j * dilation + len(x)] @ weight[:, :, j].T
    return out


_CHUNK_FRAMES = 32768
_MAX_THREADS = 4


def _receptive_radius(weights: Dict[str, np.ndarray]) -> int:
    """Frames on each side that can influence one output frame (all convs are odd-width)."""
    r = (weights["in_w"].shape[2] - 1) // 2
    for i, dilation in enumerate(weights["dilations"]):
        r += int(dilation) * (weights[f"b{i}_w"].shape[2] - 1) // 2 + (weights[f"b{i}_p"].shape[2] - 1) // 2
    return r


def frame_embeddings(spectrogram: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    """Hidden activations before the final 1x1 class projection.

    Long inputs are split into chunks padded by the receptive radius, so every kept frame
    sees exactly the context (and zero padding at the true edges) it would in one pass. The
    chunks run on a few threads: NumPy releases the GIL inside matmul and ufuncs.
    """
    validate_frame_weights(weights)
    n = len(spectrogram)
    if n <= 2 * _CHUNK_FRAMES:
        return _frame_embeddings_pass(spectrogram, weights)
    radius = _receptive_radius(weights)
    out = np.empty((n, weights["in_w"].shape[0]), dtype=np.float32)

    def run(start: int) -> None:
        end = min(n, start + _CHUNK_FRAMES)
        lo, hi = max(0, start - radius), min(n, end + radius)
        out[start:end] = _frame_embeddings_pass(spectrogram[lo:hi], weights)[start - lo : end - lo]

    starts = range(0, n, _CHUNK_FRAMES)
    with ThreadPoolExecutor(max_workers=max(1, min(_MAX_THREADS, os.cpu_count() or 1))) as pool:
        list(pool.map(run, starts))
    return out


def _frame_embeddings_pass(spectrogram: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    x = np.maximum(0.0, _conv1d_same(spectrogram, weights["in_w"], weights["in_b"], 1))
    for i, dilation in enumerate(weights["dilations"]):
        y = np.maximum(0.0, _conv1d_same(x, weights[f"b{i}_w"], weights[f"b{i}_b"], int(dilation)))
        x = x + _conv1d_same(y, weights[f"b{i}_p"], weights[f"b{i}_pb"], 1)
    return x


def frame_probabilities_from_embeddings(embeddings: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    """Softmax probabilities ``(T, 3)`` in ``CLASSES`` order."""
    logits = _conv1d_same(embeddings, weights["out_w"], weights["out_b"], 1)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def predict_frames(
    spectrogram: np.ndarray,
    weights: Optional[Dict[str, np.ndarray]],
) -> Optional[np.ndarray]:
    """Run FrameNet inference on a normalized spectrogram ``(T, F)``."""
    if weights is None or len(spectrogram) == 0:
        return None
    if spectrogram.shape[1] != weights["in_w"].shape[1]:
        raise ValueError(
            f"Spectrogram has {spectrogram.shape[1]} frequency bins, "
            f"but frame model expects {weights['in_w'].shape[1]}"
        )
    return frame_probabilities_from_embeddings(frame_embeddings(spectrogram, weights), weights)
