"""Typed inter-stage domain records for the PCG analysis engine.

All inter-stage communication uses explicit, structured dataclasses — zero untyped
dicts, zero English tooltip prose, and zero pandas/Qt dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, Optional, Tuple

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
    cuts: Tuple[float, ...] = ()  # seconds at which the recording is not continuous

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
# State timeline
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StateSpan:
    """One half-open cardiac state span ``[start, end)`` in analysis samples."""

    start: int
    end: int
    state: str
    source: str = "measured"  # "measured" | "nominal_s2" (an S2 placed by rhythm, not heard)

    @property
    def center(self) -> float:
        return 0.5 * (self.start + self.end)

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class StateTimeline:
    """Ordered, non-overlapping state spans. Samples outside them, before and after the beats, are unknown."""

    n_samples: int
    sample_rate: int
    spans: Tuple[StateSpan, ...] = ()

    def sound_centers_sec(self, state: str) -> np.ndarray:
        """Midpoint times (seconds) of every span with ``span.state == state``."""
        sr = float(self.sample_rate)
        return np.asarray([s.center / sr for s in self.spans if s.state == state], dtype=np.float64)

    def to_dense_labels(self) -> np.ndarray:
        """Per-sample ``int8`` state labels; uncovered samples are ``STATE_UNKNOWN``."""
        labels = np.full(self.n_samples, STATE_UNKNOWN, dtype=np.int8)
        for sp in self.spans:
            labels[max(0, sp.start) : max(0, sp.end)] = STATE_LABELS_ENCODING.get(sp.state, STATE_UNKNOWN)
        return labels


# ─────────────────────────────────────────────────────────────────────────────
# Detection records
# ─────────────────────────────────────────────────────────────────────────────

class PeakType(Enum):
    """Classification verdict attached to each Peak or Beat."""

    S1_PAIRED = "S1 (Paired)"
    S2_PAIRED = "S2 (Paired)"
    LONE_S1 = "Lone S1"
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
    """Verdict and numeric scores of one Peak (zero English prose)."""

    sample: int
    peak_type: PeakType
    s1_prob: float
    s2_prob: float
    noise_prob: float
    selected_s1: bool

    @property
    def label(self) -> str:
        return self.peak_type.value


@dataclass(frozen=True)
class DetectionResult:
    """Outputs of beat detection."""

    s1_peaks: np.ndarray                     # sorted int64 S1 sample indices
    s1_s2_pairs: Tuple[Tuple[int, int], ...] # (s1_sample, s2_sample) pairs
    attributions: Dict[int, BeatAttribution] # keyed by Peak sample index
    state_probs: Optional[np.ndarray] = None # (T, 4) FrameNet probabilities of S1, systole, S2, diastole
    timeline: Optional[StateTimeline] = None # None with fewer than two beats
    confidence: float = 0.0                  # how clearly FrameNet prefers the decoded labels to swapped ones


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
    windowed_hrv: WindowedHrv
    hrv_global_freq: Optional[Dict[str, float]]
    hrv_summary: Dict[str, Any]
    peak_bpm_time_sec: Optional[float] = None
    recovery_end_time_sec: Optional[float] = None
    uncertain_bpm: Optional[np.ndarray] = None  # the curve where the beats are doubtful, NaN elsewhere
    rr_times: Optional[np.ndarray] = None  # seconds, at the end of each finely timed S1-S1 interval
    rr_sec: Optional[np.ndarray] = None
    rr_used: Optional[np.ndarray] = None  # which of those intervals HRV counts

    @property
    def full_bpm(self) -> np.ndarray:
        """The BPM curve with its uncertain stretches filled in."""
        if self.uncertain_bpm is None:
            return self.smoothed_bpm
        return np.where(np.isfinite(self.smoothed_bpm), self.smoothed_bpm, self.uncertain_bpm)

    @property
    def uncertain_fraction(self) -> float:
        """Share of the known BPM curve that is uncertain."""
        known = int(np.isfinite(self.full_bpm).sum())
        return 1.0 - float(np.isfinite(self.smoothed_bpm).sum()) / known if known else 0.0
