"""Shared dataset paths for benchmarking and training."""
from __future__ import annotations

import os
from pathlib import Path


def dataset_root() -> Path:
    override = os.environ.get("PCG_DATASETS")
    if override:
        return Path(override).expanduser().resolve()
    candidates = [
        Path(r"c:\Users\WXP\Documents\GitHub\cardiology-research-library\Datasets\PCG"),
        Path(__file__).resolve().parents[2] / "cardiology-research-library" / "Datasets" / "PCG",
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return candidates[0]


def manual_root() -> Path:
    override = os.environ.get("PCG_MANUAL_INPUTS")
    if override:
        return Path(override).expanduser().resolve()
    candidates = [
        Path(__file__).resolve().parents[1] / "inputs",
        Path(r"c:\Users\WXP\Documents\GitHub\bpm_analysis\inputs"),
    ]
    for p in candidates:
        if p.is_dir():
            return p
    return candidates[0]


ROOT = dataset_root()
MANUAL_ROOT = manual_root()
CIRCOR_TRAINING = ROOT / "circor-digiscope-1.0.3" / "training_data"
PASCAL_ROOT = ROOT / "pascal-chs-2011"
PHYSIONET_2016 = ROOT / "physionet-challenge-2016"
EPHNOGRAM_ROOT = ROOT / "physionet-ephnogram"
