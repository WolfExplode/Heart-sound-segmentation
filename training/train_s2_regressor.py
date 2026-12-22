"""Train the cycle-conditioned S2 delay HistGradientBoostingRegressor using OOF FrameNet probs.

Exports ``pcg/engine/models/s2_regressor.npz`` with explicit ``feature_names`` schema metadata.
Trains on CirCor training cycles (gold-standard S2 labels) plus clean Manual cycles.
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
from sklearn.ensemble import HistGradientBoostingRegressor

from pcg.engine.detectors.learned.features import build_s2_cycle_features
from pcg.engine.models import S2_MODEL_PATH, tree_scores
from training.datasets import CACHE_DIR, export_tree_model, prepare_training_cache


def _cycle_targets(
    s1_sec: np.ndarray,
    s2_sec: np.ndarray,
    windows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select complete labeled cycles containing exactly one S2 and return ``(cycle_idx, delay_sec)``."""
    if len(s1_sec) < 2 or len(s2_sec) == 0 or len(windows) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    i = s2_sec.searchsorted(s1_sec)
    keep = np.zeros(len(s1_sec) - 1, dtype=bool)
    for a, b in windows:
        keep |= (s1_sec[:-1] >= a) & (s1_sec[1:] <= b)
    j = np.flatnonzero(keep & (np.diff(i) == 1))
    delays = s2_sec[i[j]] - s1_sec[j]
    plausible = (delays >= 0.06) & (delays <= 0.50)
    return j[plausible], delays[plausible]


def _extract_one(task: Tuple[Dict, np.ndarray, float]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...]]]:
    meta, probs, manual_weight = task
    with np.load(meta["npz"]) as d:
        env = d["envelope"].astype(np.float64)
        sr = int(d["sample_rate"].item())
        fr = int(d["frame_rate"].item())
        gt_s1 = np.sort(d["gt_s1"].astype(np.float64))
        gt_s2 = np.sort(d["gt_s2"].astype(np.float64))
        windows = d["windows"].astype(np.float64)

    if len(gt_s1) < 2 or len(gt_s2) == 0:
        return None
    s1_samples = np.rint(gt_s1 * sr).astype(np.int64)
    s1_samples = np.clip(s1_samples, 0, len(env) - 1)
    j, delays = _cycle_targets(s1_samples / float(sr), gt_s2, windows)
    if len(j) == 0:
        return None

    ftable = build_s2_cycle_features(s1_samples, env, sr, probs, frame_rate=fr)
    weight = manual_weight if meta["source"] == "manual" else 1.0
    return ftable.values[j], delays.astype(np.float64), np.full(len(j), weight, dtype=np.float32), ftable.names


def _init_worker() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    logging.getLogger().setLevel(logging.ERROR)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train cycle-conditioned S2 delay regressor.")
    ap.add_argument("--work", type=Path, default=CACHE_DIR)
    ap.add_argument("--output", type=Path, default=S2_MODEL_PATH)
    ap.add_argument("--max-iter", type=int, default=250)
    ap.add_argument("--manual-weight", type=float, default=0.5)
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

    tasks = [(m, oof[m["key"]], args.manual_weight) for m in train_meta
             if m["key"] in oof and m["source"] != "ephnogram"]  # its S2 times are averages over many beats
    print(f"Extracting named S2 cycle features across {len(tasks)} recordings...", flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as ex:
        rows = [r for r in ex.map(_extract_one, tasks, chunksize=8) if r is not None]

    feature_names = rows[0][3]
    x = np.vstack([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    w = np.concatenate([r[2] for r in rows])
    print(f"Fitting HistGradientBoostingRegressor on {x.shape[0]} cycles x {x.shape[1]} named features...", flush=True)

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=args.max_iter,
        max_depth=6,
        max_leaf_nodes=23,
        min_samples_leaf=35,
        learning_rate=0.08,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x, y, sample_weight=w)
    exported = export_tree_model(model, feature_names, args.output)

    sample = x[:500]
    np.testing.assert_allclose(
        model.predict(sample),
        tree_scores(sample, exported, feature_names=feature_names),
        atol=1e-5,
    )
    print(f"Exported {args.output} ({len(feature_names)} named features) in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
