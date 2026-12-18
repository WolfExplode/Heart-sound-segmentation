"""Typed inter-stage domain records for the PCG analysis engine.

All inter-stage communication uses explicit, structured dataclasses — zero untyped
dicts, zero English tooltip prose, and zero pandas/Qt dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Cardiac state encoding (single source of truth)
# ─────────────────────────────────────────────────────────────────────────────

STATE_S1 = 0
STATE_SYSTOLE = 1
STATE_S2 = 2
STATE_DIASTOLE = 3
STATE_UNKNOWN = 4

STATE_LABELS_ENCODING: Dict[str, int] = {
    "S1": STATE_S1,
    "systole": STATE_SYSTOLE,
    "S2": STATE_S2,
    "diastole": STATE_DIASTOLE,
    "unknown": STATE_UNKNOWN,
}

REAL_STATES = frozenset({"S1", "systole", "S2", "diastole"})
SOUND_STATES = frozenset({"S1", "S2"})


# ─────────────────────────────────────────────────────────────────────────────
# Audio & signal conditioning records
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AudioSignal:
    """In-memory mono float32 audio signal passed into the pure engine."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32) if arr.shape[1] > 1 else arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError(f"AudioSignal expects 1-D mono or 2-D audio, got shape {arr.shape}")
        sr = int(self.sample_rate)
        if sr <= 0:
            raise ValueError(f"AudioSignal sample_rate must be positive, got {self.sample_rate!r}")
        object.__setattr__(self, "samples", np.ascontiguousarray(arr))
        object.__setattr__(self, "sample_rate", sr)

    @property
    def duration_sec(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


@dataclass(frozen=True)
class NoiseSegment:
    """One contiguous HF-noise interval detected from the inverse-band envelope."""

    start: float
    end: float
    duration_ms: float = 0.0
    peak: float = 0.0
    mean: float = 0.0
    threshold: float = 0.0
    min_amplitude_gate: float = 0.0

    def to_sample_span(self, sample_rate: int, n_samples: int) -> Optional[Tuple[int, int]]:
        if sample_rate <= 0 or n_samples <= 0:
            return None
        if not (math.isfinite(self.start) and math.isfinite(self.end)) or self.end <= self.start:
            return None
        lo = max(0, int(math.floor(self.start * sample_rate)))
        hi = min(n_samples, max(lo + 1, int(math.ceil(self.end * sample_rate))))
        return (lo, hi)


@dataclass(frozen=True)
class ConditionedSignal:
    """Immutable outputs of signal conditioning: envelopes, noise floor, HF spans, spectrogram."""

    bandpass_envelope: np.ndarray
    sample_rate: int
    noise_floor: np.ndarray
    troughs: np.ndarray
    inverse_band_envelope: Optional[np.ndarray]
    noise_removed_envelope: Optional[np.ndarray]
    analysis_audio: np.ndarray
    spectrogram: np.ndarray  # (n_frames, n_bins) float32 at frame_rate Hz
    frame_rate: int = 100
    noise_segments: Tuple[NoiseSegment, ...] = ()
    detected_hum_hz: Optional[float] = None

    @property
    def envelope(self) -> np.ndarray:
        """Primary detection envelope (HF-noise-subtracted when available)."""
        return (
            self.noise_removed_envelope
            if self.noise_removed_envelope is not None
            else self.bandpass_envelope
        )

    @property
    def n_samples(self) -> int:
        return int(len(self.envelope))

    @property
    def duration_sec(self) -> float:
        n = self.n_samples
        return float(n) / float(self.sample_rate) if self.sample_rate > 0 and n > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Proposals & Detection records
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProposalSet:
    """Unified candidate Peaks extracted from the envelope and (optionally) FrameNet."""

    candidates: np.ndarray             # sorted unique int64 sample indices (envelope U frame)
    envelope_peaks: np.ndarray         # sorted int64 envelope-only peaks
    frame_injected: np.ndarray         # sorted int64 frame-only peaks injected
    trough_height: np.ndarray          # per-candidate height above adjacent sanitized troughs
    frame_probs: Optional[np.ndarray]  # (T, 3) float32 [other, S1, S2] at frame_rate Hz

    @property
    def n_candidates(self) -> int:
        return int(len(self.candidates))


class PeakType(Enum):
    """Classification verdict attached to each candidate Peak or Beat."""

    S1_PAIRED = "S1 (Paired)"
    S2_PAIRED = "S2 (Paired)"
    LONE_S1 = "Lone S1"
    S1_REPAIRED = "S1 (Noise Repaired)"
    S2_REPAIRED = "S2 (Noise Repaired)"
    NOISE = "Noise/Rejected"

    @classmethod
    def is_s1(cls, label: str) -> bool:
        s = (label or "").strip()
        return s.startswith("S1") or s.startswith("Lone S1")

    @classmethod
    def is_s2(cls, label: str) -> bool:
        return (label or "").strip().startswith("S2")

    @classmethod
    def kind_of(cls, label: str) -> str:
        s = (label or "").strip()
        if s.startswith("S1") or s.startswith("Lone S1"):
            return "S1"
        if s.startswith("S2"):
            return "S2"
        if s.startswith("Noise"):
            return "NOISE"
        return "other"


@dataclass(frozen=True)
class BeatAttribution:
    """Structured numeric score breakdown for one candidate Peak (zero English prose)."""

    sample: int
    peak_type: PeakType
    s1_prob: float
    s2_prob: float
    noise_prob: float
    selected_s1: bool
    source: str = "measured"  # "measured" | "frame_injected" | "noise_repaired"
    lens_scores: Tuple[Tuple[str, float], ...] = ()

    @property
    def label(self) -> str:
        return self.peak_type.value


@dataclass(frozen=True)
class DetectionResult:
    """Outputs of a BeatDetector adapter before Pass 3 timeline construction."""

    detector_name: str
    s1_peaks: np.ndarray                     # sorted int64 S1 sample indices
    s1_s2_pairs: Tuple[Tuple[int, int], ...] # (s1_sample, s2_sample) pairs
    attributions: Dict[int, BeatAttribution] # keyed by candidate/beat sample index
    candidates: np.ndarray                   # all evaluated candidate indices
    frame_probs: Optional[np.ndarray] = None
    learned_phase: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# StateTimeline & Phase curves
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StateSpan:
    """One half-open cardiac state span ``[start, end)`` in analysis samples."""

    start: int
    end: int
    state: str
    s1: Optional[int] = None
    s2: Optional[int] = None
    s1_next: Optional[int] = None
    source: str = "measured"  # "measured" | "noise_repaired" | "nominal_s2"

    @property
    def center(self) -> float:
        return 0.5 * (self.start + self.end)

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class PhaseCurves:
    """Measured systole and diastole durations (sparse cleaned points + 50 ms dense rasters)."""

    systole_t: np.ndarray
    systole_dur: np.ndarray
    systole_times: np.ndarray
    systole: np.ndarray
    diastole_t: np.ndarray
    diastole_dur: np.ndarray
    diastole_times: np.ndarray
    diastole: np.ndarray


# ─────────────────────────────────────────────────────────────────────────────
# Metrics & Quality records
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class WindowedHrv:
    """Sliding beat-window HRV series (pure NumPy arrays)."""

    time: np.ndarray
    rmssdc: np.ndarray
    sdnn: np.ndarray
    bpm: np.ndarray
    lf_power: Optional[np.ndarray] = None
    hf_power: Optional[np.ndarray] = None
    total_power: Optional[np.ndarray] = None
    lf_hf_ratio: Optional[np.ndarray] = None

    @property
    def empty(self) -> bool:
        return len(self.time) == 0

    def __len__(self) -> int:
        return len(self.time)


@dataclass(frozen=True)
class QualityReport:
    """Post-hoc BPM plausibility gate verdict (diagnostic only, never triggers retries)."""

    failed: bool
    reasons: Tuple[str, ...] = ()
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"failed": self.failed, "reasons": list(self.reasons), "metrics": dict(self.metrics)}


@dataclass(frozen=True)
class MetricsResult:
    """Single-clock cardiac metrics derived strictly from the canonical final S1 beats."""

    bpm_times_raw: np.ndarray
    instant_bpm_raw: np.ndarray
    bpm_times: np.ndarray
    smoothed_bpm: np.ndarray
    bpm_summary: Optional[Dict[str, float]]
    major_inclines: List[Dict[str, float]]
    major_declines: List[Dict[str, float]]
    hrr_stats: Optional[Dict[str, float]]
    peak_recovery_stats: Optional[Dict[str, float]]
    peak_exertion_stats: Optional[Dict[str, float]]
    windowed_hrv: WindowedHrv
    hrv_global_freq: Optional[Dict[str, float]]
    hrv_summary: Dict[str, Any]
    peak_bpm_time_sec: Optional[float] = None
    recovery_end_time_sec: Optional[float] = None
