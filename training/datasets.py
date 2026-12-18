"""Unified training dataset preparation using canonical pcg.annotation and pcg.audio.

Caches conditioned signals (spectrogram, envelope, envelope peaks) under
``outputs/train_cache/`` so FrameNet, S1 scorer, and S2 regressor training all
consume the exact same pure-engine preprocessing with zero legacy CSV dependencies.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from benchmarking.datasets import CIRCOR_TRAINING, MANUAL_ROOT
from benchmarking.run_benchmark import collect_manual_pairs
from benchmarking.scoring import (
    Span,
    labeled_windows,
    load_circor_tsv,
    manual_held_out_set,
    s1_centers,
    s2_centers,
    split_circor_recordings,
)
from pcg import annotation, audio
from pcg.engine.config import DEFAULT_CONFIG
from pcg.engine.proposals import extract_envelope_peaks
from pcg.engine.signal import condition_signal

CACHE_DIR = Path("outputs/train_cache")
IGNORE = -1
FRAME_LABELS = {"S1": 1, "S2": 2, "systole": 0, "diastole": 0}


def manual_source_group(name: str) -> str:
    """Group Manual recordings likely sharing an uploader/subject into one CV fold."""
    handle = re.search(r"@([A-Za-z0-9_]+)", name)
    if handle:
        return "@" + handle.group(1).lower()
    if "remileith" in name.lower():
        return "remileith"
    if re.match(r"(\[rest\] )?#\d+ ", name):
        return "numbered-series"
    return name


def circor_subject_group(name: str) -> str:
    return "circor:" + Path(name).stem.split("_")[0]


def spans_to_frame_labels(
    spans: Sequence[Span], n_frames: int, frame_rate: int = 100,
) -> np.ndarray:
    y = np.full(n_frames, IGNORE, dtype=np.int64)
    for a, b, kind in spans:
        lo = max(0, int(round(a * frame_rate)))
        hi = min(n_frames, int(round(b * frame_rate)))
        if hi > lo:
            y[lo:hi] = FRAME_LABELS.get(kind, IGNORE)
    return y


def _cache_key(source: str, wav_path: Path) -> str:
    h = hashlib.sha1(f"{source}:{wav_path.name}:{wav_path.stat().st_size}".encode("utf-8")).hexdigest()[:16]
    return f"{source}_{h}"


def _prepare_one(task: Tuple[str, str, str, str]) -> Dict[str, Any]:
    source, wav_s, label_s, cache_dir_s = task
    wav_path, label_path = Path(wav_s), Path(label_s)
    cache_dir = Path(cache_dir_s)
    key = _cache_key(source, wav_path)
    npz_path = cache_dir / "signals" / f"{key}.npz"

    if source == "manual":
        ann = annotation.load(label_path)
        derived = annotation.derived_states(ann.spans)
        gt_s1 = np.asarray([s.center for s in ann.spans if s.kind == annotation.S1], dtype=np.float64)
        gt_s2 = np.asarray([s.center for s in ann.spans if s.kind == annotation.S2], dtype=np.float64)
        manual_origin = np.asarray([s.origin == annotation.ORIGIN_HAND for s in ann.spans if s.kind in annotation.SOUNDS], dtype=bool)
        sound_centers = np.asarray([s.center for s in ann.spans if s.kind in annotation.SOUNDS], dtype=np.float64)
        windows = np.asarray(labeled_windows([(a, b, k) for a, b, k in derived if k != annotation.NOISY]), dtype=np.float64)
        group = manual_source_group(wav_path.name)
    else:
        derived = load_circor_tsv(label_path)
        gt_s1 = np.asarray(s1_centers(derived), dtype=np.float64)
        gt_s2 = np.asarray(s2_centers(derived), dtype=np.float64)
        manual_origin = np.zeros(0, dtype=bool)
        sound_centers = np.zeros(0, dtype=np.float64)
        windows = np.asarray(labeled_windows(derived), dtype=np.float64)
        group = circor_subject_group(wav_path.name)

    if not npz_path.is_file():
        sig = condition_signal(audio.load_signal(wav_path), DEFAULT_CONFIG.signal)
        env = sig.envelope.astype(np.float32)
        env_peaks = extract_envelope_peaks(sig.envelope, sig.sample_rate, sig.noise_floor, DEFAULT_CONFIG.proposals)
        y_frames = spans_to_frame_labels(derived, len(sig.spectrogram), sig.frame_rate)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            spectrogram=sig.spectrogram.astype(np.float32),
            envelope=env,
            envelope_peaks=env_peaks.astype(np.int64),
            sample_rate=np.int32(sig.sample_rate),
            frame_rate=np.int32(sig.frame_rate),
            y_frames=y_frames.astype(np.int8),
            gt_s1=gt_s1,
            gt_s2=gt_s2,
            windows=windows.reshape(-1, 2) if len(windows) else np.zeros((0, 2), dtype=np.float64),
            sound_centers=sound_centers,
            manual_origin=manual_origin,
        )

    with np.load(npz_path) as d:
        n_labelled = int((d["y_frames"] != IGNORE).sum())

    return {
        "key": key,
        "source": source,
        "name": wav_path.name,
        "group": group,
        "npz": str(npz_path),
        "n_labelled": n_labelled,
    }


def _init_worker() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    logging.getLogger().setLevel(logging.ERROR)


def prepare_training_cache(
    *,
    cache_dir: Path = CACHE_DIR,
    include_circor: bool = True,
    jobs: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Prepare cached conditioned signals for training recordings and held-out manual test files.

    Strictly excludes both the 25% held-out Manual split and all 862 CirCor unseen-subject
    test recordings from the returned ``train_records`` list.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    manual_pairs = collect_manual_pairs(MANUAL_ROOT)
    reserved = manual_held_out_set([ann for _, ann in manual_pairs])

    train_tasks: List[Tuple[str, str, str, str]] = []
    held_tasks: List[Tuple[str, str, str, str]] = []
    for wav, ann in manual_pairs:
        task = ("manual", str(wav), str(ann), str(cache_dir))
        if ann in reserved:
            held_tasks.append(task)
        else:
            train_tasks.append(task)

    if include_circor and CIRCOR_TRAINING.is_dir():
        circor_train, _ = split_circor_recordings(CIRCOR_TRAINING)
        for wav, tsv in circor_train:
            train_tasks.append(("circor", str(wav), str(tsv), str(cache_dir)))

    with ProcessPoolExecutor(jobs, initializer=_init_worker) as ex:
        train_meta = list(ex.map(_prepare_one, train_tasks, chunksize=8))
        held_meta = list(ex.map(_prepare_one, held_tasks, chunksize=4))
    return train_meta, held_meta


def assign_balanced_group_folds(records: Sequence[Dict[str, Any]], n_folds: int = 4) -> Dict[str, int]:
    """Assign whole source/subject groups to balanced folds (largest group first)."""
    groups: Dict[str, int] = {}
    for r in records:
        groups[r["group"]] = groups.get(r["group"], 0) + int(r["n_labelled"])
    fold_of: Dict[str, int] = {}
    loads = [0] * n_folds
    for g in sorted(groups, key=lambda k: (-groups[k], k)):
        k = int(np.argmin(loads))
        fold_of[g] = k
        loads[k] += groups[g]
    return fold_of


def export_tree_model(
    model,
    feature_names: Sequence[str],
    path: Path,
) -> Dict[str, np.ndarray]:
    """Export a fitted sklearn HistGradientBoosting model with explicit schema metadata."""
    from pcg.engine.models.bundle import TREE_SCHEMA_VERSION, validate_tree_model

    trees = [iteration[0].nodes for iteration in model._predictors]
    width = max(len(t) for t in trees)
    arrays: Dict[str, np.ndarray] = {}
    for key, field_name in (
        ("feature", "feature_idx"),
        ("threshold", "num_threshold"),
        ("left", "left"),
        ("right", "right"),
        ("value", "value"),
        ("missing_left", "missing_go_to_left"),
    ):
        dtype = np.float64 if key in ("value", "threshold") else np.int32
        table = np.zeros((len(trees), width), dtype=dtype)
        for i, tree in enumerate(trees):
            table[i, : len(tree)] = tree[field_name]
            if key == "feature":
                table[i, : len(tree)][tree["is_leaf"].astype(bool)] = -1
        arrays[key] = table

    payload: Dict[str, np.ndarray] = {
        "schema_version": np.int32(TREE_SCHEMA_VERSION),
        "feature_names": np.asarray(list(feature_names), dtype="U"),
        "bias": np.asarray(model._baseline_prediction.item(), dtype=np.float64),
        "depth": np.int32(model.max_depth),
        **arrays,
    }
    validate_tree_model(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return payload
