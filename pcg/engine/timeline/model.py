"""Canonical StateTimeline value object: one ordered, non-overlapping StateSpan partition.

Dense per-sample labels (``to_dense_labels()``) and canonical S1 beats (``s1_beats()``)
are pure derived views. Uncovered leading/trailing margins default to ``STATE_UNKNOWN``
rather than ``STATE_DIASTOLE``, eliminating spurious coverage desyncs.
"""
from __future__ import annotations

import bisect
from dataclasses import replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import TimelineConfig
from ..math_utils import clean_duration_series, dense_raster
from ..types import (
    PhaseCurves,
    STATE_LABELS_ENCODING,
    STATE_UNKNOWN,
    StateSpan,
)


def clamp_spans(spans: Sequence[StateSpan]) -> List[StateSpan]:
    """Sort by start and clamp each span to end no later than the next span starts."""
    ordered = sorted(spans, key=lambda s: (s.start, -s.end))
    out: List[StateSpan] = []
    for i, sp in enumerate(ordered):
        a0, a1 = sp.start, sp.end
        if i + 1 < len(ordered):
            a1 = min(a1, ordered[i + 1].start)
        if a1 > a0:
            out.append(replace(sp, start=a0, end=a1))
    return out


def make_sequential_spans(spans: Sequence[StateSpan]) -> List[StateSpan]:
    """Resolve overlaps: sound spans (S1/S2) win over gap spans (systole/diastole)."""
    sounds = clamp_spans([s for s in spans if s.state in ("S1", "S2")])
    starts = [s.start for s in sounds]
    gaps: List[StateSpan] = []
    for sp in spans:
        if sp.state in ("S1", "S2"):
            continue
        a0, a1 = sp.start, sp.end
        k = bisect.bisect_right(starts, a0)
        if k > 0:
            a0 = max(a0, sounds[k - 1].end)
        if k < len(sounds):
            a1 = min(a1, starts[k])
        if a1 > a0:
            gaps.append(replace(sp, start=a0, end=a1))
    return clamp_spans(sounds + gaps)


class StateTimeline:
    """Canonical non-overlapping cardiac-state partition over ``[0, n_samples)``."""

    def __init__(self, n_samples: int, sample_rate: int, spans: Optional[Sequence[StateSpan]] = None):
        self.n_samples = int(n_samples)
        self.sample_rate = int(sample_rate)
        self.spans: Tuple[StateSpan, ...] = tuple(spans or ())

    def with_spans(self, spans: Sequence[StateSpan]) -> "StateTimeline":
        return StateTimeline(self.n_samples, self.sample_rate, tuple(spans))

    def sequential(self) -> "StateTimeline":
        """Return a new StateTimeline guaranteed free of overlapping spans."""
        return self.with_spans(make_sequential_spans(self.spans))

    def real_spans(self) -> List[StateSpan]:
        """All cardiac-state spans excluding transient ``'unknown'`` holes."""
        return [s for s in self.spans if s.state != "unknown"]

    def s1_beats(self) -> np.ndarray:
        """Sorted unique canonical S1 sample indices present in the timeline."""
        beats = sorted({
            int(s.s1) if s.s1 is not None else int(round(s.center))
            for s in self.spans
            if s.state == "S1"
        })
        return np.asarray(beats, dtype=np.int64)

    def repaired_s1_beats(self) -> np.ndarray:
        """The subset of ``s1_beats`` interpolated by noise repair rather than measured."""
        return np.asarray(sorted({
            int(s.s1) if s.s1 is not None else int(round(s.center))
            for s in self.spans
            if s.state == "S1" and s.source == "noise_repaired"
        }), dtype=np.int64)

    def sound_centers_sec(self, state: str) -> np.ndarray:
        """Midpoint times (seconds) of every span with ``span.state == state``."""
        sr = float(self.sample_rate)
        return np.asarray([s.center / sr for s in self.spans if s.state == state], dtype=np.float64)

    def to_dense_labels(self) -> np.ndarray:
        """Derive per-sample ``int8`` state labels; uncovered samples are ``STATE_UNKNOWN``."""
        labels = np.full(self.n_samples, STATE_UNKNOWN, dtype=np.int8)
        for sp in self.spans:
            code = STATE_LABELS_ENCODING.get(sp.state)
            if code is None:
                continue
            a = max(0, int(sp.start))
            b = min(self.n_samples, int(sp.end))
            if b > a:
                labels[a:b] = code
        return labels

    def measured_phase_curves(
        self,
        noise_ivs: Optional[List[Tuple[int, int]]],
        cfg: TimelineConfig = TimelineConfig(),
    ) -> PhaseCurves:
        """Measure cleaned sparse + 50 ms dense systole and diastole duration curves."""
        sr = float(self.sample_rate)

        def _series(phase: str) -> Tuple[np.ndarray, np.ndarray]:
            t_list: List[float] = []
            d_list: List[float] = []
            for sp in self.spans:
                if sp.state != phase or sp.end <= sp.start:
                    continue
                t_mid = sp.center / sr
                dur = sp.width / sr
                if np.isfinite(t_mid) and np.isfinite(dur) and dur > 0:
                    t_list.append(t_mid)
                    d_list.append(dur)
            if not t_list:
                return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            t = np.asarray(t_list, dtype=np.float64)
            d = np.asarray(d_list, dtype=np.float64)
            order = np.argsort(t)
            return clean_duration_series(
                t[order],
                d[order],
                noise_ivs,
                self.sample_rate,
                half_window_sec=cfg.phase_outlier_window_sec,
                mad_k=cfg.phase_outlier_mad_k,
                clamp_min=cfg.phase_duration_clamp_min_sec,
                clamp_max=cfg.phase_duration_clamp_max_sec,
            )

        sys_t, sys_dur = _series("systole")
        sys_times, sys_dense = dense_raster(sys_t, sys_dur, self.n_samples, self.sample_rate)
        dia_t, dia_dur = _series("diastole")
        dia_times, dia_dense = dense_raster(dia_t, dia_dur, self.n_samples, self.sample_rate)
        return PhaseCurves(
            systole_t=sys_t,
            systole_dur=sys_dur,
            systole_times=sys_times,
            systole=sys_dense,
            diastole_t=dia_t,
            diastole_dur=dia_dur,
            diastole_times=dia_times,
            diastole=dia_dense,
        )
