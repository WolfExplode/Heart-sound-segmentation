"""Structural Defect checks and post-hoc BPM plausibility gate.

All invariant checks operate on the canonical ``StateTimeline`` and the
``BeatAttribution`` records. Because ``StateTimeline.to_dense_labels()`` marks
uncovered margins as ``STATE_UNKNOWN``, genuine label/span desyncs are still
detected without emitting false-positive coverage defects on leading/trailing silence.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import QualityConfig
from .math_utils import spans_cut
from .types import (
    BeatAttribution,
    PeakType,
    QualityReport,
    STATE_LABELS_ENCODING,
    STATE_UNKNOWN,
    StateSpan,
    StateTimeline,
)

KIND_OVERLAP = "overlap"
KIND_PEAK_STATE = "peak/state swap"
KIND_SEQUENCE = "sequence"
KIND_COVERAGE = "coverage"
KIND_PLAUSIBILITY = "plausibility gate"

KINDS = (KIND_OVERLAP, KIND_PEAK_STATE, KIND_SEQUENCE, KIND_COVERAGE, KIND_PLAUSIBILITY)

_NEXT = {"S1": "systole", "systole": "S2", "S2": "diastole", "diastole": "S1"}
_REAL = frozenset(_NEXT)


@dataclass(frozen=True)
class Defect:
    kind: str
    start: float  # seconds
    end: float
    message: str

    def shifted(self, offset_sec: float) -> "Defect":
        return Defect(self.kind, self.start + offset_sec, self.end + offset_sec, self.message)


def check_bpm_plausibility(
    bpm_times: np.ndarray,
    instant_bpm: np.ndarray,
    total_duration_sec: float,
    cfg: QualityConfig = QualityConfig(),
    *,
    confidence: float = 1.0,
    cuts: Sequence[float] = (),
) -> QualityReport:
    """Warn when raw instantaneous BPM is implausible or the detector was unsure (diagnostic only)."""
    bt = np.asarray(bpm_times, dtype=np.float64)
    ib = np.asarray(instant_bpm, dtype=np.float64)
    if len(ib) == 0 or total_duration_sec <= 0:
        return QualityReport(failed=False)

    reasons: List[str] = []
    metrics: Dict[str, float] = {}
    enough = len(ib) >= cfg.bpm_min_beats_for_fraction_checks

    range_frac = float(np.mean((ib < cfg.bpm_min_physiological) | (ib > cfg.bpm_max_physiological)))
    metrics["range_violation_frac"] = range_frac
    if enough and range_frac > cfg.bpm_anomaly_fraction_threshold:
        reasons.append(
            f"{range_frac * 100:.0f}% of beats outside {cfg.bpm_min_physiological:.0f}-{cfg.bpm_max_physiological:.0f} BPM"
        )

    if len(ib) >= 2:
        raw_ratio = ib[1:] / np.maximum(ib[:-1], 1e-9)
        sym_ratio = np.maximum(raw_ratio, 1.0 / np.maximum(raw_ratio, 1e-9))
        jump_frac = float(np.mean((sym_ratio > cfg.bpm_jump_ratio_threshold) & ~spans_cut(bt, cuts)))
        metrics["jump_fraction"] = jump_frac
        if enough and jump_frac > cfg.bpm_anomaly_fraction_threshold:
            reasons.append(
                f"{jump_frac * 100:.0f}% of beat-to-beat intervals jump by >{(cfg.bpm_jump_ratio_threshold - 1) * 100:.0f}%"
            )
    else:
        metrics["jump_fraction"] = 0.0

    if len(bt) >= 2:
        gaps = np.diff(bt)
        gi = int(np.argmax(gaps))
        max_gap = float(gaps[gi])
        metrics["max_gap_sec"] = max_gap
        if max_gap > cfg.bpm_coverage_gap_sec:
            reasons.append(f"{max_gap:.1f}s silent gap with no detected beat (at {bt[gi]:.1f}s)")
    else:
        metrics["max_gap_sec"] = 0.0

    last_t = float(bt[-1]) if len(bt) else 0.0
    cov = last_t / float(total_duration_sec)
    trail_gap = float(total_duration_sec) - last_t
    metrics["trailing_coverage_frac"] = cov
    metrics["confidence"] = float(confidence)
    if confidence < cfg.min_confidence:
        reasons.append(f"the detector is unsure of its S1 and S2 labels (confidence {100 * confidence:.0f}%)")
    if cov < cfg.bpm_trailing_coverage_frac and trail_gap > cfg.bpm_coverage_gap_sec:
        reasons.append(
            f"beat detection stops at {last_t:.1f}s, only {cov * 100:.0f}% of the {total_duration_sec:.1f}s recording"
        )

    return QualityReport(failed=bool(reasons), reasons=tuple(reasons), metrics=metrics)


def find_overlaps(spans: Sequence[StateSpan], sample_rate: int) -> List[Defect]:
    sr = float(sample_rate)
    ordered = sorted((s for s in spans if s.end > s.start), key=lambda s: (s.start, s.end))
    active: List[StateSpan] = []
    out: List[Defect] = []
    for cur in ordered:
        active = [a for a in active if a.end > cur.start]
        for prev in active:
            lo, hi = max(prev.start, cur.start), min(prev.end, cur.end)
            if hi > lo:
                out.append(Defect(
                    KIND_OVERLAP, lo / sr, hi / sr,
                    f"{prev.state} and {cur.state} overlap by {(hi - lo) / sr * 1000:.0f} ms",
                ))
        active.append(cur)
    return out


def find_sequence_violations(
    spans: Sequence[StateSpan], sample_rate: int, cuts: Sequence[float] = (),
) -> List[Defect]:
    """States out of order, except across the *cuts* (seconds), where any state may follow any other."""
    sr = float(sample_rate)
    cut_samples = {int(round(t * sr)) for t in cuts}
    segs = sorted(((s.start, s.end, s.state) for s in spans if s.end > s.start and s.state in _REAL))
    runs: List[Tuple[int, int, str]] = []
    for a0, a1, st in segs:
        if runs and st == runs[-1][2] and a0 <= runs[-1][1] and a0 not in cut_samples:
            runs[-1] = (runs[-1][0], max(runs[-1][1], a1), st)
        else:
            runs.append((a0, a1, st))

    out: List[Defect] = []
    for (p0, p1, pn), (c0, c1, cn) in zip(runs, runs[1:]):
        if c0 == p1 and _NEXT[pn] != cn and c0 not in cut_samples:
            suffix = " — missing S1" if pn == "diastole" and cn == "S2" else ""
            out.append(Defect(KIND_SEQUENCE, p0 / sr, c1 / sr, f"{pn} -> {cn} (expected {_NEXT[pn]}){suffix}"))
    return out


def find_peak_state_mismatches(
    attributions: Dict[int, BeatAttribution],
    spans: Sequence[StateSpan],
    sample_rate: int,
) -> List[Defect]:
    sr = float(sample_rate)
    ordered = sorted((s for s in spans if s.end > s.start), key=lambda s: s.start)
    starts = [s.start for s in ordered]
    out: List[Defect] = []
    for sample, attr in sorted(attributions.items()):
        kind = PeakType.kind_of(attr.label)
        if kind not in ("S1", "S2"):
            continue
        k = bisect.bisect_right(starts, sample)
        if k == 0:
            continue
        sp = ordered[k - 1]
        if sp.start <= sample < sp.end and sp.state in ("S1", "S2") and sp.state != kind:
            out.append(Defect(
                KIND_PEAK_STATE, sp.start / sr, sp.end / sr,
                f"{attr.label} peak at {sample / sr:.2f}s sits under an {sp.state} state",
            ))
    return out


def find_coverage_desync(
    dense_labels: np.ndarray,
    spans: Sequence[StateSpan],
    sample_rate: int,
) -> List[Defect]:
    """Flag samples where dense labels hold a real state disagreeing with ``spans``."""
    sr = float(sample_rate)
    n = len(dense_labels)
    if n == 0:
        return []
    strip = np.full(n, STATE_UNKNOWN, dtype=np.int8)
    for sp in spans:
        a, b = max(0, sp.start), min(n, sp.end)
        if b > a:
            strip[a:b] = STATE_LABELS_ENCODING.get(sp.state, STATE_UNKNOWN)
    desync = (dense_labels != STATE_UNKNOWN) & (strip != dense_labels)
    if not np.any(desync):
        return []
    padded = np.concatenate(([False], desync, [False]))
    diff = np.diff(padded.astype(np.int8))
    inv = {v: k for k, v in STATE_LABELS_ENCODING.items()}
    out: List[Defect] = []
    for lo, hi in zip(np.flatnonzero(diff == 1).tolist(), np.flatnonzero(diff == -1).tolist()):
        lbl = inv.get(int(dense_labels[lo]), str(int(dense_labels[lo])))
        st = inv.get(int(strip[lo]), "<none>")
        out.append(Defect(KIND_COVERAGE, lo / sr, hi / sr, f"labels say {lbl} but state spans say {st}"))
    return out


def find_defects(
    timeline: Optional[StateTimeline],
    attributions: Dict[int, BeatAttribution],
    sample_rate: int,
    duration_sec: float,
    quality: QualityReport,
    cuts: Sequence[float] = (),
) -> List[Defect]:
    """Collect all structural invariant violations of one analysis run, sorted by time."""
    spans = timeline.spans if timeline is not None else []
    out: List[Defect] = []
    if sample_rate > 0:
        out.extend(find_overlaps(spans, sample_rate))
        out.extend(find_peak_state_mismatches(attributions, spans, sample_rate))
        out.extend(find_sequence_violations(spans, sample_rate, cuts))
        if timeline is not None and timeline.n_samples > 0:
            out.extend(find_coverage_desync(timeline.to_dense_labels(), spans, sample_rate))
    if quality.failed:
        out.append(Defect(KIND_PLAUSIBILITY, 0.0, float(duration_sec), "; ".join(quality.reasons)))
    out.sort(key=lambda d: (d.start, d.end, d.kind))
    return out
