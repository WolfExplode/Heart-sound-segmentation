"""Canonical per-beat S1/S2 detection scoring (Springer et al. 2016 conventions)."""
from __future__ import annotations

import csv
import hashlib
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
    return [c for c in centers if any(a <= c <= b for a, b in windows)]


def _greedy_match(ref: Sequence[float], pred: Sequence[float], tol: float) -> Tuple[List[Optional[int]], List[bool]]:
    used = [False] * len(pred)
    matched: List[Optional[int]] = []
    for rc in ref:
        best_j: Optional[int] = None
        best_d = tol
        for j, pc in enumerate(pred):
            if used[j]:
                continue
            d = abs(pc - rc)
            if d <= best_d:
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
    out: Dict[float, Dict[str, int]] = {}
    for tol in tolerances:
        ref_to_pred, pred_used = _greedy_match(ref, pred, tol)
        tp = sum(1 for j in ref_to_pred if j is not None)
        fn = len(ref) - tp
        fp = sum(1 for u in pred_used if not u)
        flip = sum(
            1
            for i, j in enumerate(ref_to_pred)
            if j is None and any(abs(pc - ref[i]) <= tol for pc in opposite_pred)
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


def manual_held_out_set(annotation_paths: Sequence[Path]) -> set[Path]:
    """Deterministically reserve 25% of each difficulty subfolder as unseen manual test files."""
    reserved: set[Path] = set()
    for group in sorted({p.parent for p in annotation_paths}):
        members = sorted(
            (p for p in annotation_paths if p.parent == group),
            key=lambda p: hashlib.sha256(p.name.encode("utf-8")).digest(),
        )
        reserved.update(members[: max(1, round(len(members) / 4))])
    return reserved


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
