"""Train the heuristic-free unified S1 HistGradientBoosting scorer using OOF FrameNet probabilities.

Exports ``pcg/engine/models/s1_scorer.npz`` with explicit ``feature_names`` schema metadata
so any future feature drift is caught immediately at load/score time.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import logging
import os
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from pcg.engine.config import DEFAULT_CONFIG
from pcg.engine.detectors.learned.features import build_s1_features
from pcg.engine.models import S1_MODEL_PATH, tree_scores
from pcg.engine.proposals import inject_frame_candidates
from training.datasets import CACHE_DIR, export_tree_model, prepare_training_cache


def _assign_targets(times: np.ndarray, gt_s1: np.ndarray, tol: float = 0.09) -> np.ndarray:
    y = np.zeros(len(times), dtype=np.int8)
    if len(times) == 0 or len(gt_s1) == 0:
        return y
    for center in gt_s1:
        idx = int(np.searchsorted(times, center))
        lo, hi = max(0, idx - 1), min(len(times), idx + 1)
        nearest = min(range(lo, hi), key=lambda i: abs(times[i] - center))
        if abs(times[nearest] - center) <= tol:
            y[nearest] = 1
    return y


def _annotation_weights(times: np.ndarray, sound_centers: np.ndarray, manual_origin: np.ndarray) -> np.ndarray:
    if len(sound_centers) == 0 or len(times) == 0:
        return np.ones(len(times), dtype=np.float32)
    order = np.argsort(sound_centers)
    c = sound_centers[order]
    m = manual_origin[order]
    right = np.minimum(c.searchsorted(times), len(c) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(np.abs(times - c[right]) < np.abs(times - c[left]), right, left)
    return np.where(m[nearest], 2.0, 1.0).astype(np.float32)


def _extract_one(task: Tuple[Dict, np.ndarray, float]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...]]]:
    meta, probs, source_weight = task
    with np.load(meta["npz"]) as d:
        env = d["envelope"].astype(np.float64)
        spec = d["spectrogram"].astype(np.float32)
        env_peaks = d["envelope_peaks"].astype(np.int64)
        sr = int(d["sample_rate"].item())
        fr = int(d["frame_rate"].item())
        gt_s1 = d["gt_s1"].astype(np.float64)
        windows = d["windows"].astype(np.float64)
        sound_centers = d["sound_centers"].astype(np.float64)
        manual_origin = d["manual_origin"].astype(bool)

    injected = inject_frame_candidates(env_peaks, env, sr, probs, fr, DEFAULT_CONFIG.proposals)
    peaks = np.union1d(env_peaks, injected).astype(np.int64)
    if len(peaks) < 4 or len(windows) == 0:
        return None

    times = peaks.astype(np.float64) / float(sr)
    valid = np.zeros(len(peaks), dtype=bool)
    for a, b in windows:
        valid |= (times >= a) & (times <= b)
    if not np.any(valid):
        return None

    ftable = build_s1_features(peaks, env, sr, spec, probs, frame_rate=fr, cfg=DEFAULT_CONFIG.decoder)
    y = _assign_targets(times, gt_s1)
    if meta["source"] == "manual":
        w = _annotation_weights(times, sound_centers, manual_origin)
    else:
        w = np.full(len(peaks), source_weight, dtype=np.float32)
    return ftable.values[valid], y[valid], w[valid], ftable.names


def _init_worker() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    logging.getLogger().setLevel(logging.ERROR)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train heuristic-free unified S1 HistGB scorer.")
    ap.add_argument("--work", type=Path, default=CACHE_DIR)
    ap.add_argument("--output", type=Path, default=S1_MODEL_PATH)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--circor-weight", type=float, default=1.0)
    ap.add_argument("--ephnogram-weight", type=float, default=0.4)
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()

    t0 = time.perf_counter()
    oof_path = args.work / "frame_oof.npz"
    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing {oof_path} — run training.train_frame_model first")

    train_meta, _ = prepare_training_cache(cache_dir=args.work, jobs=args.jobs)
    with np.load(oof_path) as data:
        keys = [str(k) for k in data["keys"].tolist()]
        oof = {k: data[f"p{i}"] for i, k in enumerate(keys)}

    weights = {"manual": 1.0, "circor": args.circor_weight, "ephnogram": args.ephnogram_weight}
    tasks = [(m, oof[m["key"]], weights[m["source"]]) for m in train_meta if m["key"] in oof]
    print(f"Extracting named S1 features across {len(tasks)} training recordings...", flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as ex:
        rows = [r for r in ex.map(_extract_one, tasks, chunksize=8) if r is not None]

    feature_names = rows[0][3]
    x = np.vstack([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    w = np.concatenate([r[2] for r in rows])
    print(f"Fitting HistGradientBoostingClassifier on {x.shape[0]} rows x {x.shape[1]} named features...", flush=True)

    model = HistGradientBoostingClassifier(
        max_iter=args.max_iter,
        max_leaf_nodes=27,
        max_depth=6,
        min_samples_leaf=35,
        learning_rate=0.08,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x, y, sample_weight=w)
    exported = export_tree_model(model, feature_names, args.output)

    # Verify NumPy evaluator matches sklearn decision_function on a sample batch
    sample = x[:500]
    np.testing.assert_allclose(
        model.decision_function(sample),
        tree_scores(sample, exported, feature_names=feature_names),
        atol=1e-5,
    )
    print(f"Exported {args.output} ({len(feature_names)} named features) in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
