"""HF-noise clearing, frequent-overlap safeguard, and scaled cardiac cycle interpolation."""
from __future__ import annotations

import bisect
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import TimelineConfig
from ..math_utils import bpm_at_time, phase_durations
from ..physiology import cardiac_intervals
from ..types import NoiseSegment, PhaseCurves, StateSpan
from .model import StateTimeline


def noise_sample_intervals(
    segments: Sequence[NoiseSegment], sample_rate: int, n_samples: int,
) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for seg in segments:
        span = seg.to_sample_span(sample_rate, n_samples)
        if span is not None:
            out.append(span)
    return out


def merge_sorted_intervals(ivs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ivs:
        return []
    ordered = sorted(((int(a), int(b)) for a, b in ivs), key=lambda t: (t[0], t[1]))
    out = [ordered[0]]
    for a, b in ordered[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def active_noise_intervals(ivs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge HF-noise windows, dropping any window anchored at sample 0 (leading edge)."""
    merged = merge_sorted_intervals(ivs)
    if merged and merged[0][0] == 0:
        merged = merged[1:]
    return merged


def spans_intersect(a0: int, a1: int, b0: int, b1: int) -> bool:
    return int(b0) < int(a1) and int(b1) > int(a0)


def intersects_any(lo: int, hi: int, merged: Sequence[Tuple[int, int]], n_samples: int) -> bool:
    """True if ``[lo, hi)`` meets any interval of *merged* (sorted, disjoint, as from merge_sorted_intervals)."""
    # Disjoint sorted intervals have increasing ends: skip straight to the first that ends after lo.
    first = bisect.bisect_right(merged, int(lo), key=lambda iv: int(iv[1]))
    for nlo, nhi in merged[first:]:
        if int(nlo) >= int(hi):
            break
        nlo = max(0, int(nlo))
        nhi = min(n_samples, int(nhi))
        if nhi > nlo and spans_intersect(lo, hi, nlo, nhi):
            return True
    return False


def frequent_s1_noise_overlap(
    spans: Sequence[StateSpan],
    intervals: Sequence[Tuple[int, int]],
    n_samples: int,
    cfg: TimelineConfig = TimelineConfig(),
) -> bool:
    """True when HF-noise windows intersect >= guard fraction of detected S1 sounds."""
    s1s = [(s.start, s.end) for s in spans if s.state == "S1"]
    if len(s1s) < cfg.noise_repair_guard_min_s1:
        return False
    merged = active_noise_intervals(intervals)
    flagged = sum(intersects_any(a, b, merged, n_samples) for a, b in s1s)
    return flagged >= cfg.noise_repair_guard_overlap_frac * len(s1s)


def _clear_hf_noise_spans(timeline: StateTimeline, noise_ivs: Sequence[Tuple[int, int]]) -> StateTimeline:
    merged = active_noise_intervals(noise_ivs)
    if not merged:
        return timeline

    segs = sorted(timeline.spans, key=lambda s: (s.start, s.end))
    s1_idx = [i for i, s in enumerate(segs) if s.state == "S1"]
    drop: set[int] = set()
    cleared_ranges: List[Tuple[int, int]] = []

    for k in range(len(s1_idx) - 1):
        i, j = s1_idx[k], s1_idx[k + 1]
        s1_lo, s1_hi = segs[i].start, segs[i].end
        next_s1_lo = segs[j].start
        if intersects_any(s1_lo, s1_hi, merged, timeline.n_samples):
            lo, first = s1_lo, i
        elif any(
            segs[m].state == "diastole" and intersects_any(segs[m].start, segs[m].end, merged, timeline.n_samples)
            for m in range(i + 1, j)
        ):
            lo, first = s1_hi, i + 1
        else:
            continue
        drop.update(range(first, j))
        hi = min(timeline.n_samples, next_s1_lo)
        if hi > lo:
            cleared_ranges.append((max(0, lo), hi))

    if not drop:
        return timeline

    kept = [s for i, s in enumerate(segs) if i not in drop]
    unknown = [StateSpan(start=lo, end=hi, state="unknown") for lo, hi in merge_sorted_intervals(cleared_ranges)]
    return timeline.with_spans(sorted(kept + unknown, key=lambda s: (s.start, s.end)))


def _fill_unknown_runs(
    timeline: StateTimeline,
    bpm_prior: Tuple[np.ndarray, np.ndarray],
    fallback_bpm: float,
    phase_curves: Optional[PhaseCurves],
    cfg: TimelineConfig,
) -> StateTimeline:
    ordered = sorted(timeline.spans, key=lambda s: (s.start, s.end))
    if not any(s.state == "unknown" for s in ordered):
        return timeline

    sr = float(timeline.sample_rate)
    sys_t = phase_curves.systole_times if phase_curves is not None else None
    sys_d = phase_curves.systole if phase_curves is not None else None
    dia_t = phase_curves.diastole_times if phase_curves is not None else None
    dia_d = phase_curves.diastole if phase_curves is not None else None
    s1_by_end: Dict[int, StateSpan] = {s.end: s for s in ordered if s.state == "S1"}

    out: List[StateSpan] = []
    for sp in ordered:
        if sp.state != "unknown":
            out.append(sp)
            continue

        gap_lo, gap_hi = sp.start, sp.end
        gap_width = gap_hi - gap_lo
        if gap_width < 4:
            out.append(sp)
            continue

        prev_s1 = s1_by_end.get(gap_lo)
        start_after_s1 = prev_s1 is not None
        anchor_s1_pk = prev_s1.s1 if prev_s1 is not None else None

        t_mid = (gap_lo + gap_hi) / 2.0 / sr
        bpm = bpm_at_time(t_mid, bpm_prior, fallback_bpm)
        ivs = cardiac_intervals(bpm, cfg)
        s1_sec, sys_sec, s2_sec, dia_sec = phase_durations(t_mid, bpm, ivs, sys_t, sys_d, dia_t, dia_d)

        p0_s1 = max(1, int(round(s1_sec * sr)))
        p0_sys = max(1, int(round(sys_sec * sr)))
        p0_s2 = max(1, int(round(s2_sec * sr)))
        p0_dia = max(1, int(round(dia_sec * sr)))
        cyc0 = p0_s1 + p0_sys + p0_s2 + p0_dia
        part0 = p0_sys + p0_s2 + p0_dia

        best_k, best_scale, best_abs = -1, 1.0, 1e9
        base_len = part0 if start_after_s1 else 0
        k_center = max(0, round((gap_width - base_len) / cyc0))
        for k in range(max(0, k_center - 2), k_center + 3):
            pat0 = base_len + k * cyc0
            if pat0 <= 0:
                continue
            sc = gap_width / float(pat0)
            if abs(sc - 1.0) < best_abs:
                best_abs, best_scale, best_k = abs(sc - 1.0), sc, k
        if best_k < 0:
            out.append(sp)
            continue

        if abs(best_scale - 1.0) > cfg.rebuild_max_scale_deviation:
            logging.warning(
                "HF-noise rebuild [%d, %d): scale %.1f%% exceeds +/-%.0f%% (K=%d).",
                gap_lo, gap_hi, (best_scale - 1.0) * 100.0, cfg.rebuild_max_scale_deviation * 100.0, best_k,
            )

        p_s1 = max(1, int(round(s1_sec * sr * best_scale)))
        p_sys = max(1, int(round(sys_sec * sr * best_scale)))
        p_s2 = max(1, int(round(s2_sec * sr * best_scale)))
        p_dia = max(1, int(round(dia_sec * sr * best_scale)))

        cursor, end = int(gap_lo), int(gap_hi)

        def emit(lo: int, hi: int, phase: str, *, s1=None, s2=None, s1_next=None):
            if hi > lo:
                out.append(StateSpan(
                    start=lo, end=hi, state=phase, s1=s1, s2=s2, s1_next=s1_next, source="noise_repaired",
                ))

        while cursor < end:
            if start_after_s1:
                s1 = anchor_s1_pk if anchor_s1_pk is not None else cursor
                start_after_s1 = False
            else:
                s1 = cursor
                cursor = min(end, cursor + p_s1)
                emit(s1, cursor, "S1", s1=s1)
            s2 = min(end, cursor + p_sys)
            dia = min(end, s2 + p_s2)
            next_s1 = dia + p_dia
            if end - next_s1 < (p_s1 + p_sys + p_s2 + p_dia) // 2:
                next_s1 = end
            emit(cursor, s2, "systole", s1=s1, s2=s2, s1_next=next_s1)
            emit(s2, dia, "S2", s1=s1, s2=s2, s1_next=next_s1)
            emit(dia, next_s1, "diastole", s1=s1, s2=s2, s1_next=next_s1)
            cursor = next_s1

    out.sort(key=lambda s: (s.start, s.end))
    return timeline.with_spans(out)


def repair_hf_noise(
    timeline: StateTimeline,
    noise_ivs: Sequence[Tuple[int, int]],
    bpm_prior: Tuple[np.ndarray, np.ndarray],
    fallback_bpm: float,
    phase_curves: PhaseCurves,
    cfg: TimelineConfig,
) -> Tuple[StateTimeline, Optional[str]]:
    """Apply HF-noise clearing and rebuild unless guarded; returns ``(timeline, skipped_reason)``."""
    if not noise_ivs or not cfg.enable_noise_repair:
        return timeline, None
    if cfg.use_frequent_noise_guard and frequent_s1_noise_overlap(
        timeline.real_spans(), noise_ivs, timeline.n_samples, cfg,
    ):
        return timeline, "frequent S1 overlap"
    cleared = _clear_hf_noise_spans(timeline, noise_ivs)
    rebuilt = _fill_unknown_runs(cleared, bpm_prior, fallback_bpm, phase_curves, cfg)
    return rebuilt, None
