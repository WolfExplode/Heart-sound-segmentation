"""FrameNet: pure-NumPy 1-D U-Net giving the cardiac state probabilities of every 10 ms frame.

The network averages pairs of 10 ms frames, halves the time resolution ``DEPTH`` times, then
climbs back up, joining each level with the matching one on the way down. The model is two such
networks, trained differently, whose probabilities are averaged.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

FRAME_MODEL_PATH = Path(__file__).resolve().parent / "frame_model.npz"
FRAME_SCHEMA_VERSION = 3
STATES = ("S1", "systole", "S2", "diastole")  # the network's outputs
DEPTH = 4  # times the network halves the time resolution

FRAMES_PER_STEP = 2  # 10 ms spectrogram frames averaged into one network step
STRIDE = FRAMES_PER_STEP * 2**DEPTH  # frames per step of the deepest level
_CHUNK_FRAMES = STRIDE * 1024
_CONTEXT_FRAMES = STRIDE * 16  # more than can influence one output frame on either side
_MAX_THREADS = 4

_BLOCKS = [f"down{i}" for i in range(DEPTH + 1)] + [f"up{i}" for i in range(DEPTH)]
_LAYERS = frozenset({"out_w", "out_b"} | {f"{block}_{part}{i}" for block in _BLOCKS for part in "wb" for i in range(2)})
_REQUIRED = _LAYERS | {"schema_version", "frame_rate", "band_hz"}


def split_networks(arrays: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], ...]:
    """The layers of each network in a model file, where every layer is stacked over the networks."""
    version = int(np.asarray(arrays.get("schema_version", 0)).item())
    if version != FRAME_SCHEMA_VERSION:
        raise ValueError(f"Unsupported frame model schema_version={version} (expected {FRAME_SCHEMA_VERSION})")
    missing = _REQUIRED - arrays.keys()
    if missing:
        raise ValueError(f"Frame model weights missing required keys: {sorted(missing)}")
    return tuple(
        {name: arrays[name][i].astype(np.float32) for name in _LAYERS} for i in range(len(arrays["out_w"]))
    )


@lru_cache(maxsize=1)
def load_networks() -> Tuple[Dict[str, np.ndarray], ...]:
    """The bundled production networks."""
    with np.load(FRAME_MODEL_PATH, allow_pickle=False) as data:
        return split_networks({name: data[name] for name in data.files})


def _conv1d_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Zero-padded 'same' 1-D convolution. ``x``: ``(T, C_in)``, ``weight``: ``(C_out, C_in, K)``."""
    k = weight.shape[2]
    xp = np.pad(x, ((k // 2, k // 2), (0, 0)))
    out = np.broadcast_to(bias, (len(x), len(bias))).astype(np.float32, copy=True)
    for j in range(k):
        out += xp[j : j + len(x)] @ weight[:, :, j].T
    return out


def _block(x: np.ndarray, weights: Dict[str, np.ndarray], name: str) -> np.ndarray:
    for i in range(2):
        x = np.maximum(0.0, _conv1d_same(x, weights[f"{name}_w{i}"], weights[f"{name}_b{i}"]))
    return x


def _upsample_linear(x: np.ndarray) -> np.ndarray:
    """Network steps to 10 ms frames, interpolating between step centers."""
    before, after = np.concatenate([x[:1], x[:-1]]), np.concatenate([x[1:], x[-1:]])
    out = np.empty((2 * len(x), x.shape[1]), dtype=np.float32)
    out[0::2] = 0.75 * x + 0.25 * before
    out[1::2] = 0.75 * x + 0.25 * after
    return out


def _state_logits_pass(spectrogram: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    n = len(spectrogram)
    x = np.pad(spectrogram, ((0, -n % STRIDE), (0, 0))).astype(np.float32, copy=False)
    x = x.reshape(-1, FRAMES_PER_STEP, x.shape[1]).mean(axis=1)
    skips = []
    for level in range(DEPTH + 1):
        if level:
            x = x.reshape(-1, 2, x.shape[1]).max(axis=1)
        x = _block(x, weights, f"down{level}")
        skips.append(x)
    for level in reversed(range(DEPTH)):
        x = _block(np.concatenate([np.repeat(x, 2, axis=0), skips[level]], axis=1), weights, f"up{level}")
    return _upsample_linear(_conv1d_same(x, weights["out_w"], weights["out_b"]))[:n]


def state_logits(spectrogram: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    """Unnormalized ``(T, 4)`` scores in ``STATES`` order.

    Long inputs are split into chunks with enough context on each side that every kept frame gets
    the value one pass would give it. The chunks run on a few threads: NumPy releases the GIL
    inside matmul and ufuncs.
    """
    n = len(spectrogram)
    if n <= 2 * _CHUNK_FRAMES:
        return _state_logits_pass(spectrogram, weights)
    out = np.empty((n, len(STATES)), dtype=np.float32)

    def run(start: int) -> None:
        end = min(n, start + _CHUNK_FRAMES)
        lo, hi = max(0, start - _CONTEXT_FRAMES), min(n, end + _CONTEXT_FRAMES)
        out[start:end] = _state_logits_pass(spectrogram[lo:hi], weights)[start - lo : end - lo]

    with ThreadPoolExecutor(max_workers=max(1, min(_MAX_THREADS, os.cpu_count() or 1))) as pool:
        list(pool.map(run, range(0, n, _CHUNK_FRAMES)))
    return out


def state_probabilities(logits: np.ndarray) -> np.ndarray:
    """Softmax over ``STATES``."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def predict_states(spectrogram: np.ndarray, networks: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
    """``(T, 4)`` probabilities in ``STATES`` order for a normalized spectrogram ``(T, F)``, averaged over *networks*."""
    if len(spectrogram) == 0:
        return np.empty((0, len(STATES)), dtype=np.float32)
    n_bins = networks[0]["down0_w0"].shape[1]
    if spectrogram.shape[1] != n_bins:
        raise ValueError(f"Spectrogram has {spectrogram.shape[1]} frequency bins, but frame model expects {n_bins}")
    with ThreadPoolExecutor(max_workers=len(networks)) as pool:
        return sum(pool.map(lambda net: state_probabilities(state_logits(spectrogram, net)), networks)) / len(networks)
