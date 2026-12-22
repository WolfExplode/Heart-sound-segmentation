"""Canonical per-beat S1/S2 detection scoring (Springer et al. 2016 conventions)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import wave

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


def split_circor_recordings(root: Path | str) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministic subject-disjoint split matching the original CirCor benchmark (1000 train, 862 unseen test)."""
    root_p = Path(root)
    recs = [(tsv.with_suffix(".wav"), tsv) for tsv in sorted(root_p.glob("*.tsv")) if tsv.with_suffix(".wav").is_file()]
    random.Random(0).shuffle(recs)
    train = recs[:1000]
    train_subjects = {wav.stem.split("_")[0] for wav, _ in train}
    test = [(wav, tsv) for wav, tsv in recs if wav.stem.split("_")[0] not in train_subjects]
    return train, test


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
