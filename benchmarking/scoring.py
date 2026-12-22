"""Canonical per-beat S1/S2 detection scoring (Springer et al. 2016 conventions)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np

DEFAULT_TOLERANCES_SEC: Tuple[float, ...] = (0.06, 0.10)
Span = Tuple[float, float, str]  # (start_sec, end_sec, state)
CODE_TO_STATE = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}


def span_center(start: float, end: float) -> float:
    return 0.5 * (start + end)


def s1_centers(spans: Sequence[Span]) -> List[float]:
    return [span_center(s, e) for s, e, st in spans if st.upper() == "S1"]


def s2_centers(spans: Sequence[Span]) -> List[float]:
    return [span_center(s, e) for s, e, st in spans if st.upper() == "S2"]


def filter_to_windows(centers: Sequence[float], windows: Sequence[Tuple[float, float]]) -> List[float]:
    if not windows:
        return list(centers)
    merged: List[List[float]] = []
    for a, b in sorted(windows):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    starts = [a for a, _ in merged]
    return [c for c in centers if (k := bisect_right(starts, c)) and c <= merged[k - 1][1]]


def _greedy_match(ref: Sequence[float], pred: Sequence[float], tol: float) -> Tuple[List[Optional[int]], List[bool]]:
    """Match each reference, in order, to its nearest unused prediction (*pred* must be sorted)."""
    used = [False] * len(pred)
    matched: List[Optional[int]] = []
    for rc in ref:
        best_j: Optional[int] = None
        best_d = tol
        for j in range(bisect_left(pred, rc - tol - 1e-9), bisect_right(pred, rc + tol + 1e-9)):
            d = abs(pred[j] - rc)
            if not used[j] and d <= best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            used[best_j] = True
        matched.append(best_j)
    return matched, used


def score_file(
    ref: Sequence[float],
    pred: Sequence[float],
    opposite_pred: Sequence[float],
    tolerances: Tuple[float, ...] = DEFAULT_TOLERANCES_SEC,
) -> Dict[float, Dict[str, int]]:
    pred, opposite_pred = sorted(pred), sorted(opposite_pred)
    out: Dict[float, Dict[str, int]] = {}
    for tol in tolerances:
        ref_to_pred, pred_used = _greedy_match(ref, pred, tol)
        tp = sum(1 for j in ref_to_pred if j is not None)
        fn = len(ref) - tp
        fp = sum(1 for u in pred_used if not u)
        flip = sum(
            1
            for i, j in enumerate(ref_to_pred)
            if j is None and bisect_left(opposite_pred, ref[i] - tol) < bisect_right(opposite_pred, ref[i] + tol)
        )
        out[tol] = {"tp": tp, "fn": fn, "fp": fp, "flip": flip}
    return out


def derive_metrics(counts: Dict[str, int]) -> Dict[str, float]:
    tp, fn, fp = counts["tp"], counts["fn"], counts["fp"]
    se = tp / (tp + fn) if (tp + fn) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * se * ppv / (se + ppv) if (se + ppv) else 0.0
    return {"se": se, "ppv": ppv, "f1": f1}


def load_circor_tsv(path: Path | str) -> List[Span]:
    spans: List[Span] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end, code = float(parts[0]), float(parts[1]), int(float(parts[2]))
            except ValueError:
                continue
            state = CODE_TO_STATE.get(code)
            if state is not None and end > start:
                spans.append((start, end, state))
    return spans


def labeled_windows(spans: Sequence[Span]) -> List[Tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted((s, e) for s, e, _ in spans)
    windows: List[Tuple[float, float]] = []
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e + 1e-6:
            cur_e = max(cur_e, e)
        else:
            windows.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    windows.append((cur_s, cur_e))
    return windows


def bpm_errors(
    ref: Sequence[float], pred: Sequence[float], *, window_sec: float = 10.0, min_beats: int = 4, max_rr_sec: float = 3.0,
) -> List[float]:
    """Absolute heart-rate error in each window of the recording that has enough reference beats.

    Heart rate is 60 over the median S1-S1 interval. A window where the prediction has no usable
    interval counts as an infinite error. Unlike F1, this ignores S1/S2 swaps that keep the rhythm.
    """
    ref_t, pred_t = np.sort(np.asarray(ref, dtype=float)), np.sort(np.asarray(pred, dtype=float))
    if len(ref_t) < min_beats:
        return []

    def rate(t: np.ndarray) -> Optional[float]:
        rr = np.diff(t)
        rr = rr[(rr > 0) & (rr <= max_rr_sec)]
        return 60.0 / float(np.median(rr)) if len(rr) else None

    out: List[float] = []
    start = float(ref_t[0])
    while start <= ref_t[-1]:
        lo, hi = start - 0.1, start + window_sec - 0.1
        r = ref_t[(ref_t >= lo) & (ref_t < hi)]
        truth = rate(r) if len(r) >= min_beats else None
        if truth is not None:
            guess = rate(pred_t[(pred_t >= lo) & (pred_t < hi)])
            out.append(abs(guess - truth) if guess is not None else float("inf"))
        start += window_sec
    return out


def _flipped(ref: Sequence[float], pred: Sequence[float], opposite: Sequence[float], tol: float) -> List[bool]:
    """Per reference beat (sorted), True if it was missed but the opposite sound was reported there."""
    pred, opposite = sorted(pred), sorted(opposite)
    matched, _ = _greedy_match(ref, pred, tol)
    return [
        j is None and bisect_left(opposite, r - tol) < bisect_right(opposite, r + tol) for r, j in zip(ref, matched)
    ]


def swapped_windows(
    ref: Sequence[float], pred: Sequence[float], opposite: Sequence[float],
    *, tol: float = 0.1, window_sec: float = 10.0, min_beats: int = 4,
) -> Tuple[int, int]:
    """``(swapped, total)`` windows: swapped means at least half the reference beats carry the opposite label."""
    ref = sorted(ref)
    if not ref:
        return 0, 0
    windows: Dict[int, List[bool]] = defaultdict(list)
    for r, flip in zip(ref, _flipped(ref, pred, opposite, tol)):
        windows[int((r - ref[0]) // window_sec)].append(flip)
    scored = [w for w in windows.values() if len(w) >= min_beats]
    return sum(2 * sum(w) >= len(w) for w in scored), len(scored)


def beats_by_rate(
    ref: Sequence[float], pred: Sequence[float], opposite: Sequence[float],
    limits: Sequence[int], *, tol: float = 0.1, max_rr_sec: float = 3.0,
) -> Dict[str, Dict[str, int]]:
    """Reference beats, and how many were found or swapped, per heart-rate band (BPM *limits* between bands)."""
    names = [f"under {limits[0]}", *(f"{a}-{b}" for a, b in zip(limits, limits[1:])), f"{limits[-1]} and over"]
    out = {n: {"beats": 0, "found": 0, "swapped": 0} for n in names}
    ref = sorted(ref)
    if len(ref) < 2:
        return out
    matched, _ = _greedy_match(ref, sorted(pred), tol)
    flips = _flipped(ref, pred, opposite, tol)
    for i in range(len(ref)):
        rr = [b - a for a, b in zip(ref[max(0, i - 4) : i + 5], ref[max(0, i - 4) + 1 : i + 5]) if b - a <= max_rr_sec]
        if not rr:
            continue
        band = out[names[bisect_right(limits, 60.0 / float(np.median(rr)))]]
        band["beats"] += 1
        band["found"] += matched[i] is not None
        band["swapped"] += flips[i]
    return out


def circor_other_ids(csv_path: Path | str) -> Dict[str, str]:
    """Second ID of every CirCor patient recorded in both campaigns, in both directions."""
    out: Dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            other = (row.get("Additional ID") or "").strip()
            if other and other.lower() != "nan":
                a, b = row["Patient ID"].strip(), str(int(float(other)))
                out[a], out[b] = b, a
    return out


def split_circor_recordings(root: Path | str) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministic patient-disjoint split: the 1000 recordings the models train on, and the unseen test set.

    Patients recorded in both CirCor campaigns have two IDs, so a test recording is also dropped
    when its patient was trained on under the other one.
    """
    root_p = Path(root)
    recs = [(tsv.with_suffix(".wav"), tsv) for tsv in sorted(root_p.glob("*.tsv")) if tsv.with_suffix(".wav").is_file()]
    random.Random(0).shuffle(recs)
    train = recs[:1000]
    train_subjects = {wav.stem.split("_")[0] for wav, _ in train}
    other_id = circor_other_ids(root_p.parent / "training_data.csv")
    train_subjects |= {other_id[s] for s in train_subjects if s in other_id}
    test = [(wav, tsv) for wav, tsv in recs if wav.stem.split("_")[0] not in train_subjects]
    return train, test


def load_physionet2016_mat(path: Path | str) -> List[Span]:
    """Hand-corrected states of one PhysioNet 2016 recording, without noise and cut-off sounds."""
    from scipy.io import loadmat

    rate = 2000.0
    rows = loadmat(path, simplify_cells=True)["state_ans"].reshape(-1, 2)
    return [
        ((int(a) - 1) / rate, (int(b) - 1) / rate, state)
        for (a, state), (b, following) in zip(rows, rows[1:])
        if state in CODE_TO_STATE.values() and b > a
        and (state != "S1" or following == "systole")
        and (state != "S2" or following == "diastole")
    ]


# PhysioNet 2016 is split by whole source, so the test sets come from hospitals and devices never trained on.
PHYSIONET_TRAIN_SETS, PHYSIONET_TEST_SETS = "bde", "acf"


def physionet2016_recordings(
    root: Path | str, sets: str, per_set: Optional[int] = None,
) -> List[Tuple[str, Path, Path]]:
    """``(set, wav, labels)`` of the labelled recordings in *sets*, or a fixed random sample of *per_set* from each."""
    root_p = Path(root)
    out: List[Tuple[str, Path, Path]] = []
    for name in sets:
        labels = sorted((root_p / "annotations" / "hand_corrected" / f"training-{name}_StateAns").glob("*.mat"))
        random.Random(0).shuffle(labels)
        taken = 0
        for mat in labels:
            if per_set is not None and taken >= per_set:
                break
            wav = root_p / f"training-{name}" / (mat.stem.split("_")[0] + ".wav")
            if wav.is_file() and s1_centers(load_physionet2016_mat(mat)):
                out.append((name, wav, mat))
                taken += 1
    return out


def load_pascal_tasks(root: Path | str) -> List[Tuple[str, Path, List[float]]]:
    root_p = Path(root)
    grouped: Dict[Path, List[Tuple[str, int]]] = defaultdict(list)
    with (root_p / "set_a_timing.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped[root_p / row["fname"]].append((row["sound"], int(row["location"])))
    with (root_p / "Btraining_normal_seg.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            path = root_p / "set_b" / ("normal__" + Path(row[0]).stem + ".wav")
            grouped[path] = [(state, int(x)) for state, x in zip(header[1:], row[1:]) if x]
    out: List[Tuple[str, Path, List[float]]] = []
    for path, events in grouped.items():
        if not path.is_file():
            continue
        with wave.open(str(path)) as wav:
            rate, length = wav.getframerate(), wav.getnframes()
        valid = all(
            0 <= x < length and state in ("S1", "S2")
            and (i == 0 or (events[i - 1][1] < x and events[i - 1][0] != state))
            for i, (state, x) in enumerate(events)
        )
        if valid:
            s1 = [x / rate for s, x in events if s == "S1"]
            if s1:
                out.append((path.parent.name, path, s1))
    return out
