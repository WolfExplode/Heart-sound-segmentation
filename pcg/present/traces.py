"""Self-describing workspace Trace catalog built purely from typed EngineResult data."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pcg.engine.config import DEFAULT_CONFIG, EngineConfig, TimelineConfig
from pcg.engine.math_utils import clean_duration_series
from pcg.engine.physiology import cardiac_intervals
from pcg.engine.pipeline import EngineResult
from pcg.engine.types import BeatAttribution, PeakType, StateSpan

if TYPE_CHECKING:
    from .gaps import GapDiagnostics

BPM = "BPM"
UNCERTAIN_BPM = "Uncertain BPM"  # the same curve where the detector doubts its beats
RR_ALL = "RR interval"  # between finely timed S1 sounds
RR_USED = "RR interval used for HRV"

LANE_SIGNAL = "signal"
LANE_STATES = "states"
LANE_BPM = "bpm"
LANE_INTERVALS = "intervals"
LANE_SCORES = "scores"
LANE_HRV = "hrv"
LANE_CONTRACTILITY = "contractility"

KIND_LINE = "line"
KIND_POINTS = "points"
KIND_SPANS = "spans"
KINDS = (KIND_LINE, KIND_POINTS, KIND_SPANS)

ROLE_ENVELOPE = "envelope"
ROLE_S1 = "s1"
ROLE_S2 = "s2"
ROLE_NOISE = "noise"
ROLE_SYSTOLE = "systole"
ROLE_DIASTOLE = "diastole"
ROLE_NEUTRAL = "neutral"
ROLES = (ROLE_ENVELOPE, ROLE_S1, ROLE_S2, ROLE_NOISE, ROLE_SYSTOLE, ROLE_DIASTOLE, ROLE_NEUTRAL)


@dataclass
class Trace:
    name: str
    group: str
    lane: str
    kind: str
    x: np.ndarray
    y: Optional[np.ndarray] = None
    x_end: Optional[np.ndarray] = None
    t0: float = 0.0
    dt: float = 0.0
    unit: str = ""
    role: str = ""
    estimate: bool = False
    visible: bool = False
    text: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"trace {self.name!r}: unknown kind {self.kind!r}")
        if self.role and self.role not in ROLES:
            raise ValueError(f"trace {self.name!r}: unknown role {self.role!r}")
        self.x = np.asarray(self.x if self.x is not None else [], dtype=np.float64)
        if self.y is not None:
            self.y = np.asarray(self.y, dtype=np.float64)
        if self.x_end is not None:
            self.x_end = np.asarray(self.x_end, dtype=np.float64)
        n = self.size
        if self.kind != KIND_SPANS and (self.y is None or len(self.y) != n):
            raise ValueError(f"trace {self.name!r}: y must match x")
        if self.kind == KIND_SPANS and (self.x_end is None or len(self.x_end) != n):
            raise ValueError(f"trace {self.name!r}: spans need x_end matching x")
        if self.text is not None and len(self.text) != n:
            raise ValueError(f"trace {self.name!r}: text must have one entry per item")

    @property
    def uniform(self) -> bool:
        return self.kind == KIND_LINE and self.dt > 0

    @property
    def size(self) -> int:
        return len(self.y) if self.uniform else len(self.x)

    def times(self) -> np.ndarray:
        if self.uniform:
            return self.t0 + np.arange(len(self.y), dtype=np.float64) * self.dt
        return self.x

    def shifted(self, offset_sec: float) -> "Trace":
        if not offset_sec:
            return self
        if self.uniform:
            return replace(self, t0=self.t0 + offset_sec)
        return replace(
            self,
            x=self.x + offset_sec,
            x_end=None if self.x_end is None else self.x_end + offset_sec,
        )

    def window(self, t_lo: float, t_hi: float) -> np.ndarray:
        if self.uniform:
            n = len(self.y)
            i0 = int(np.clip(np.floor((t_lo - self.t0) / self.dt), 0, n))
            i1 = int(np.clip(np.ceil((t_hi - self.t0) / self.dt) + 1, 0, n))
            return np.arange(i0, i1)
        if self.kind == KIND_SPANS:
            return np.nonzero((self.x_end >= t_lo) & (self.x <= t_hi))[0]
        return np.nonzero((self.x >= t_lo) & (self.x <= t_hi))[0]

    def value_at(self, t: float) -> Optional[float]:
        if self.kind != KIND_LINE or self.size == 0:
            return None
        xs = self.times()
        if t < xs[0] or t > xs[-1]:
            return None
        v = float(np.interp(t, xs, self.y))
        return v if np.isfinite(v) else None


def _arr(a: Any) -> Optional[np.ndarray]:
    if a is None:
        return None
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _ok_pair(x: Any, y: Any, min_len: int = 1) -> bool:
    xa, ya = _arr(x), _arr(y)
    return xa is not None and ya is not None and len(xa) == len(ya) and len(xa) >= min_len


def _sample_points(name: str, group: str, indices: Any, envelope: np.ndarray, sr: float, **kw) -> Optional[Trace]:
    if indices is None:
        return None
    idx = np.asarray(list(indices), dtype=np.int64).reshape(-1)
    idx = idx[(idx >= 0) & (idx < len(envelope))]
    if idx.size == 0:
        return None
    idx.sort()
    return Trace(name, group, LANE_SIGNAL, KIND_POINTS, x=idx / float(sr), y=envelope[idx], **kw)


def state_segments_from_timeline(
    spans: Sequence[StateSpan],
    sr: int,
    reasoning: Optional[Sequence[List[str]]] = None,
) -> List[Dict[str, Any]]:
    sr_f = float(sr)
    out: List[Dict[str, Any]] = []
    for i, sp in enumerate(spans):
        if sp.end <= sp.start:
            continue
        lines = list(reasoning[i]) if (reasoning is not None and i < len(reasoning)) else []
        out.append({
            "start_sample": sp.start,
            "end_sample": sp.end,
            "state": sp.state,
            "start": sp.start / sr_f,
            "end": sp.end / sr_f,
            "rebuild_source": "" if sp.source == "measured" else sp.source,
            "reasoning": lines,
        })
    out.sort(key=lambda s: (s["start_sample"], s["end_sample"]))
    return out


def interval_series(spans: Sequence[StateSpan], sr: int, state: str) -> Tuple[np.ndarray, np.ndarray]:
    sr_f = float(sr)
    matching = sorted((s for s in spans if s.state == state and s.end > s.start), key=lambda s: (s.start, s.end))
    t = np.array([s.center / sr_f for s in matching], dtype=np.float64)
    d = np.array([s.width / sr_f for s in matching], dtype=np.float64)
    return t, d


def duration_curve(
    spans: Sequence[StateSpan], sr: int, state: str, cfg: TimelineConfig = TimelineConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """``interval_series`` without outliers, smoothed."""
    return clean_duration_series(
        *interval_series(spans, sr, state),
        half_window_sec=cfg.phase_outlier_window_sec,
        mad_k=cfg.phase_outlier_mad_k,
        clamp_min=cfg.phase_duration_clamp_min_sec,
        clamp_max=cfg.phase_duration_clamp_max_sec,
    )


def expected_intervals_from_bpm(
    bpm_times, bpm_values, cfg: TimelineConfig = TimelineConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, b = _arr(bpm_times), _arr(bpm_values)
    if t is None or b is None or len(t) != len(b) or len(t) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    keep = np.isfinite(b)
    t, b = t[keep], b[keep]
    if len(t) > 2:
        step = max(1, int(round(1.0 / max(1e-9, float(np.median(np.diff(t)))))))
        t, b = t[::step], b[::step]
    sys_ = np.empty(len(b))
    dia = np.empty(len(b))
    for i, bpm in enumerate(b):
        ivs = cardiac_intervals(float(bpm), cfg)
        sys_[i] = ivs.s1_s2_nominal
        dia[i] = ivs.s2_s1_nominal
    return t, sys_, dia


def _segment_means(times: np.ndarray, values: np.ndarray, segment_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    if len(times) == 0:
        return np.empty(0), np.empty(0)
    bins = np.floor(times / segment_sec).astype(np.int64)
    uniq, inv = np.unique(bins, return_inverse=True)
    return (uniq + 0.5) * segment_sec, np.bincount(inv, weights=values) / np.bincount(inv)


def _peak_trough_heights(
    peaks: np.ndarray,
    envelope: np.ndarray,
    troughs: np.ndarray,
) -> np.ndarray:
    """Vectorized peak height above the higher of its two adjacent sanitized troughs."""
    idx = np.asarray(peaks, dtype=np.intp)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    amp = np.asarray(envelope[idx], dtype=np.float64)
    t = np.asarray(troughs, dtype=np.intp)
    if t.size == 0:
        return np.maximum(0.0, amp)

    ins = np.searchsorted(t, idx)
    has_l, has_r = ins > 0, ins < t.size
    col = np.zeros(idx.size, dtype=np.float64)
    l_amp = np.zeros(idx.size, dtype=np.float64)
    r_amp = np.zeros(idx.size, dtype=np.float64)
    l_amp[has_l] = envelope[t[ins[has_l] - 1]]
    r_amp[has_r] = envelope[t[ins[has_r]]]
    both = has_l & has_r
    col[both] = np.maximum(l_amp[both], r_amp[both])
    col[has_l & ~has_r] = l_amp[has_l & ~has_r]
    col[~has_l & has_r] = r_amp[~has_l & has_r]
    return np.maximum(0.0, amp - col)


def _contractility_traces(
    attributions: Dict[int, BeatAttribution],
    envelope: np.ndarray,
    troughs: np.ndarray,
    sr: float,
    window_sec: float,
) -> List[Trace]:
    groups: Dict[str, List[int]] = {"S1": [], "S2": []}
    for idx, attr in attributions.items():
        if PeakType.is_s1(attr.label):
            groups["S1"].append(int(idx))
        elif PeakType.is_s2(attr.label):
            groups["S2"].append(int(idx))
    heights = {}
    times = {}
    for k, indices in groups.items():
        arr = np.asarray(sorted(i for i in indices if 0 <= i < len(envelope)), dtype=np.int64)
        heights[k] = _peak_trough_heights(arr, envelope, troughs)
        times[k] = arr.astype(np.float64) / float(sr)

    out: List[Trace] = []
    for name, role, keys in (
        ("Average S1 contractility", ROLE_S1, ("S1",)),
        ("Average S2 contractility", ROLE_S2, ("S2",)),
        ("Average contractility", ROLE_NEUTRAL, ("S1", "S2")),
    ):
        t = np.concatenate([times[k] for k in keys])
        p = np.concatenate([heights[k] for k in keys])
        order = np.argsort(t)
        ct, cv = _segment_means(t[order], p[order], window_sec)
        if len(ct):
            out.append(Trace(name, "Result", LANE_CONTRACTILITY, KIND_LINE, x=ct, y=cv, role=role))
    return out


def collect_traces(
    result: EngineResult,
    cfg: EngineConfig = DEFAULT_CONFIG,
    *,
    gap_diagnostics: Optional[GapDiagnostics] = None,
    extra_traces: Sequence[Trace] = (),
) -> List[Trace]:
    """Build every workspace Trace directly from a typed ``EngineResult``."""
    sig = result.signal
    sr = float(sig.sample_rate)
    env = np.asarray(sig.envelope, dtype=np.float64)
    traces: List[Trace] = []

    def add(t: Optional[Trace]) -> None:
        if t is not None and t.size > 0:
            traces.append(t)

    def line(name: str, group: str, lane: str, x: Any, y: Any, **kw) -> None:
        if _ok_pair(x, y):
            add(Trace(name, group, lane, KIND_LINE, x=_arr(x), y=_arr(y), **kw))

    def points(name: str, group: str, lane: str, x: Any, y: Any, **kw) -> None:
        if _ok_pair(x, y):
            add(Trace(name, group, lane, KIND_POINTS, x=_arr(x), y=_arr(y), **kw))

    def uniform(name: str, group: str, values: Any, **kw) -> None:
        v = _arr(values)
        if v is not None and len(v):
            add(Trace(name, group, LANE_SIGNAL, KIND_LINE, x=[], y=v, dt=1.0 / sr, **kw))

    # Conditioning
    uniform("Algorithm envelope", "Preprocessing", env, role=ROLE_ENVELOPE, visible=True)
    if sig.noise_removed_envelope is not None:
        uniform("Bandpass envelope", "Preprocessing", sig.bandpass_envelope)
    uniform("Noise envelope", "Preprocessing", sig.inverse_band_envelope, role=ROLE_NOISE)
    if len(sig.noise_floor) == len(env):
        uniform("Dynamic noise floor", "Preprocessing", sig.noise_floor, estimate=True)
    add(_sample_points("Troughs", "Preprocessing", sig.troughs, env, sr))
    if sig.noise_segments:
        add(Trace(
            "HF noise events", "Preprocessing", LANE_SIGNAL, KIND_SPANS,
            x=[s.start for s in sig.noise_segments],
            x_end=[s.end for s in sig.noise_segments],
            text=[f"duration {s.duration_ms} ms, peak {s.peak}" for s in sig.noise_segments],
            role=ROLE_NOISE,
        ))

    # Detection & FrameNet
    det = result.detection
    attrs = result.attributions
    scored = sorted(
        (int(i), e) for i, e in attrs.items()
        if np.isfinite(e.s1_prob) and np.isfinite(e.s2_prob) and np.isfinite(e.noise_prob)
    )
    if scored:
        t = np.array([i for i, _ in scored], dtype=np.float64) / sr
        line("S1 score", "Detection", LANE_SCORES, t, [100.0 * e.s1_prob for _, e in scored], unit="%", role=ROLE_S1)
        line("S2 score", "Detection", LANE_SCORES, t, [100.0 * e.s2_prob for _, e in scored], unit="%", role=ROLE_S2)
        line("Noise score", "Detection", LANE_SCORES, t, [100.0 * e.noise_prob for _, e in scored], unit="%", role=ROLE_NOISE)
    if det.state_probs is not None and len(det.state_probs):
        for col, name, role in (
            (0, "Frame model S1 probability", ROLE_S1),
            (2, "Frame model S2 probability", ROLE_S2),
        ):
            add(Trace(
                name=name, group="Detection", lane=LANE_SCORES, kind=KIND_LINE,
                x=[], y=det.state_probs[:, col], t0=0.0, dt=1.0 / float(sig.frame_rate),
                role=role, estimate=True,
            ))
    if det.s1_s2_pairs:
        pt = np.array([(a + b) / 2.0 / sr for a, b in det.s1_s2_pairs], dtype=np.float64)
        pd_ = np.array([(b - a) / sr for a, b in det.s1_s2_pairs], dtype=np.float64)
        points("Paired systole", "Detection", LANE_INTERVALS, pt, pd_, unit="s")

    # Timeline
    spans = result.timeline.spans if result.timeline is not None else ()
    for phase, role in (("systole", ROLE_SYSTOLE), ("diastole", ROLE_DIASTOLE)):
        t, d = duration_curve(spans, int(sr), phase, cfg.timeline)
        line(f"Measured {phase} curve", "Timeline", LANE_INTERVALS, t, d, unit="s", role=role, visible=True)

    if gap_diagnostics is not None:
        if gap_diagnostics.large_gap_windows:
            add(Trace(
                "Large-gap windows", "Timeline", LANE_SIGNAL, KIND_SPANS,
                x=[w.start_sample / sr for w in gap_diagnostics.large_gap_windows],
                x_end=[w.end_sample / sr for w in gap_diagnostics.large_gap_windows],
                text=[w.hover_text() for w in gap_diagnostics.large_gap_windows],
            ))
        if gap_diagnostics.quiet_windows:
            add(Trace(
                "Gap quiet windows", "Timeline", LANE_SIGNAL, KIND_SPANS,
                x=[w.start_sample / sr for w in gap_diagnostics.quiet_windows],
                x_end=[w.end_sample / sr for w in gap_diagnostics.quiet_windows],
                text=[w.hover_text() for w in gap_diagnostics.quiet_windows],
                role=ROLE_NEUTRAL,
            ))
        add(_sample_points("Recovered gap peaks (insensitive)", "Timeline", gap_diagnostics.recovered_peaks_insensitive, env, sr))
        add(_sample_points("Recovered gap peaks (sensitive)", "Timeline", gap_diagnostics.recovered_peaks_sensitive, env, sr))
        add(_sample_points("Gap decision peaks (sensitive)", "Timeline", gap_diagnostics.decision_peaks_sensitive, env, sr))

    # Result
    for phase, role in (("systole", ROLE_SYSTOLE), ("diastole", ROLE_DIASTOLE)):
        t, d = interval_series(spans, int(sr), phase)
        points(f"Measured {phase}", "Result", LANE_INTERVALS, t, d, unit="s", role=role)

    m = result.metrics
    if m is not None:
        line(BPM, "Result", LANE_BPM, m.bpm_times, m.smoothed_bpm, unit="BPM", visible=True)
        if m.uncertain_bpm is not None and np.isfinite(m.uncertain_bpm).any():
            line(UNCERTAIN_BPM, "Result", LANE_BPM, m.bpm_times, m.uncertain_bpm, unit="BPM", visible=True, estimate=True)
        points("Instant BPM", "Result", LANE_BPM, m.bpm_times_raw, m.instant_bpm_raw, unit="BPM")
        if m.rr_sec is not None:
            points(RR_ALL, "Result", LANE_INTERVALS, m.rr_times, m.rr_sec, unit="s", role=ROLE_NEUTRAL)
            points(RR_USED, "Result", LANE_INTERVALS, m.rr_times[m.rr_used], m.rr_sec[m.rr_used], unit="s")
        et, esys, edia = expected_intervals_from_bpm(m.bpm_times, m.full_bpm, cfg.timeline)
        line("Expected systole from BPM", "Result", LANE_INTERVALS, et, esys, unit="s", role=ROLE_SYSTOLE, estimate=True)
        line("Expected diastole from BPM", "Result", LANE_INTERVALS, et, edia, unit="s", role=ROLE_DIASTOLE, estimate=True)
        hrv = m.windowed_hrv
        if not hrv.empty:
            line("RMSSDc", "Result", LANE_HRV, hrv.time, hrv.rmssdc, visible=True)
            line("SDNN", "Result", LANE_HRV, hrv.time, hrv.sdnn, role=ROLE_NEUTRAL)
            if hrv.lf_hf_ratio is not None:
                line("LF/HF (windowed)", "Result", LANE_HRV, hrv.time, hrv.lf_hf_ratio)

    traces.extend(_contractility_traces(attrs, env, sig.troughs, sr, cfg.metrics.contractility_average_window_sec))
    traces.extend(extra_traces)

    names = [t.name for t in traces]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate trace names: {dupes}")
    return traces
