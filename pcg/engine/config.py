"""Typed, stage-scoped frozen configuration for the PCG analysis engine.

Every stage accepts only its own small config dataclass (e.g. ``SignalConfig``,
``DecoderConfig``, ``MetricsConfig``) rather than an untyped global dictionary.
A single flat-dict codec (``EngineConfig.from_dict`` / ``to_dict``) bridges
losslessly to saved Analysis JSON manifests and CLI/benchmark overrides.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import logging
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class SignalConfig:
    """Audio conditioning, envelope extraction, dynamic noise floor, and STFT geometry."""

    analysis_start_sec: float = 0.0
    target_sample_rate: int = 600
    bandpass_low_hz: float = 30.0
    bandpass_high_hz: float = 290.0
    bandpass_order: int = 2
    envelope_smooth_window_ms: float = 40.0

    # Stationary low-frequency hum removal
    enable_hum_removal: bool = True
    hum_psd_window_sec: float = 4.0
    hum_min_freq_hz: float = 40.0
    hum_max_freq_hz: float = 100.0
    hum_min_prominence_db: float = 8.0
    hum_min_prominence_over_second_db: float = 3.0
    hum_notch_q: float = 35.0
    hum_removal_skip_if_longer_than_min: Optional[float] = 30.0

    # High-frequency inverse-band noise envelope & segments
    inverse_band_working_sample_rate: Optional[int] = 4000
    inverse_band_taper_low_hz: float = 300.0
    inverse_band_taper_high_hz: float = 600.0
    noise_segment_gate_quantile: float = 0.90
    noise_segment_gate_min_amplitude: float = 0.03
    noise_segment_merge_gap_ms: float = 500.0
    noise_segment_min_duration_ms: float = 20.0
    noise_segment_expand_ms: float = 100.0
    noise_segment_max_coverage: float = 0.40

    # Dynamic trough-based noise floor
    min_trough_distance_sec: float = 0.10
    trough_prominence_quantile: float = 0.30
    noise_floor_quantile: float = 0.30
    noise_window_sec: float = 2.5
    trough_rejection_multiplier: float = 6.0

    # 100 Hz log-power spectrogram geometry shared with FrameNet
    frame_rate: int = 100
    spectrogram_window_sec: float = 64.0 / 600.0
    spectrogram_low_hz: float = 25.0
    spectrogram_high_hz: float = 295.0


@dataclass(frozen=True)
class DecoderConfig:
    """Choosing the heartbeats from FrameNet's state probabilities (``cycle_path.py``)."""

    candidate_min_prob: float = 0.10  # smoothed P(S1) that makes a frame a possible beat
    min_rr_sec: float = 0.25
    max_rr_sec: float = 2.0
    max_lookback: int = 12  # possible beats one cycle may span
    # Cost of a cycle that is longer or shorter than the last, per unit of log ratio, up to a limit
    tempo_weight: float = 100.0
    tempo_max_change: float = 0.5

    # An S2 failing either of these within 50 ms of its time is inaudible: a Lone S1 cycle.
    s2_audible_floor_ratio: float = 1.5
    s2_audible_s1_ratio: float = 0.02  # the noise floor can be zero in clean recordings


@dataclass(frozen=True)
class TimelineConfig:
    """Expected timings and duration-curve cleaning, for display only: detection uses none of these."""

    # Weissler ejection-time and sound duration bounds
    weissler_ref_et_ms: float = 320.0
    weissler_ref_bpm: float = 60.0
    weissler_slope_ms_per_bpm: float = 1.26
    s1_s2_interval_cap_sec: float = 0.40
    min_s1_s2_interval_sec: float = 0.10
    min_s1_s2_interval_rr_fraction: float = 0.23
    min_diastole_sec: float = 0.08
    min_diastole_nominal_frac: float = 0.35
    sound_min_sec: float = 0.030
    sound_nominal_sec: float = 0.080

    # Phase-curve cleaning
    phase_outlier_window_sec: float = 10.0
    phase_outlier_mad_k: float = 2.0
    phase_duration_clamp_min_sec: float = 0.02
    phase_duration_clamp_max_sec: float = 3.0


@dataclass(frozen=True)
class MetricsConfig:
    """Single-clock BPM smoothing, recovery detection, and HRV windows."""

    output_smoothing_window_sec: float = 3.0
    bpm_max_gap_sec: float = 4.0  # BPM is left blank across longer stretches without usable beats
    # Below this mean FrameNet certainty over the surrounding beats, BPM is reported as uncertain
    bpm_min_support: float = 0.85
    bpm_support_window_beats: int = 7
    bpm_support_margin_sec: float = 1.5
    instant_bpm_outlier_window_sec: float = 8.0
    instant_bpm_outlier_mad_k: float = 8.0
    recovery_phase_duration_sec: float = 120.0
    recovery_phase_min_peak_bpm: float = 110.0
    hrv_window_size_beats: int = 40
    hrv_step_size_beats: int = 5
    hrv_min_rr_sec: float = 0.27
    hrv_max_rr_sec: float = 2.0
    hrv_max_rr_deviation: float = 0.25  # from the local median RR; larger means a missed or extra beat
    hrv_min_valid_fraction: float = 0.80
    # RMSSD leaves out beats timed worse than this, and is not given unless enough of the beat pairs remain
    hrv_max_timing_error_sec: float = 0.001
    hrv_min_timed_fraction: float = 0.5
    hrv_frequency_window_sec: float = 120.0
    enable_hrv_frequency_domain: bool = True
    hrv_global_min_duration_sec: float = 300.0
    contractility_average_window_sec: float = 1.0


@dataclass(frozen=True)
class QualityConfig:
    """When to warn that a result looks wrong (diagnostic only)."""

    bpm_min_physiological: float = 30.0
    bpm_max_physiological: float = 220.0
    bpm_jump_ratio_threshold: float = 1.35
    bpm_anomaly_fraction_threshold: float = 0.08
    bpm_coverage_gap_sec: float = 4.0
    bpm_trailing_coverage_frac: float = 0.90
    bpm_min_beats_for_fraction_checks: int = 8
    min_confidence: float = 0.75  # below this, S1 and S2 are often mislabelled


_SECTION_SPECS: Tuple[Tuple[str, type], ...] = (
    ("signal", SignalConfig),
    ("decoder", DecoderConfig),
    ("timeline", TimelineConfig),
    ("metrics", MetricsConfig),
    ("quality", QualityConfig),
)

_KEY_TO_SECTION: Dict[str, Tuple[str, str]] = {}
for _sec_name, _sec_cls in _SECTION_SPECS:
    for _f in fields(_sec_cls):
        _flat_key = f"{_sec_name}.{_f.name}"
        _KEY_TO_SECTION[_flat_key] = (_sec_name, _f.name)
        if _f.name not in _KEY_TO_SECTION:
            _KEY_TO_SECTION[_f.name] = (_sec_name, _f.name)

_warned_unknown: set[str] = set()


@dataclass(frozen=True)
class EngineConfig:
    """Complete typed configuration composed of stage-scoped frozen views."""

    signal: SignalConfig = SignalConfig()
    decoder: DecoderConfig = DecoderConfig()
    timeline: TimelineConfig = TimelineConfig()
    metrics: MetricsConfig = MetricsConfig()
    quality: QualityConfig = QualityConfig()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a flat dotted dictionary for Analysis manifests and diffing."""
        out: Dict[str, Any] = {}
        for sec_name, _ in _SECTION_SPECS:
            sec_vals = asdict(getattr(self, sec_name))
            for k, v in sec_vals.items():
                out[f"{sec_name}.{k}"] = v
        return out

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]] = None) -> "EngineConfig":
        """Build a typed EngineConfig from a nested or flat dotted/bare override dict."""
        if not data:
            return cls()
        per_section: Dict[str, Dict[str, Any]] = {name: {} for name, _ in _SECTION_SPECS}
        unknown: list[str] = []

        for key, value in data.items():
            if key in per_section and isinstance(value, Mapping):
                per_section[key].update(value)
                continue
            hit = _KEY_TO_SECTION.get(key)
            if hit is not None:
                sec_name, field_name = hit
                per_section[sec_name][field_name] = value
            else:
                unknown.append(key)

        new_unknown = sorted(set(unknown) - _warned_unknown)
        if new_unknown:  # normal for Analyses saved by an older engine
            logging.warning("Ignored unknown EngineConfig keys: %s", ", ".join(new_unknown))
        _warned_unknown.update(new_unknown)

        kwargs: Dict[str, Any] = {}
        for sec_name, sec_cls in _SECTION_SPECS:
            valid_fields = {f.name for f in fields(sec_cls)}
            filtered = {k: v for k, v in per_section[sec_name].items() if k in valid_fields}
            kwargs[sec_name] = sec_cls(**filtered)
        return cls(**kwargs)


DEFAULT_CONFIG = EngineConfig()
