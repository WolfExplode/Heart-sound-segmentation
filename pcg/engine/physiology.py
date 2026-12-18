"""Shared cardiac physiology priors: Weissler ejection-time and sound-duration bounds."""
from __future__ import annotations

from dataclasses import dataclass

from .config import TimelineConfig


@dataclass(frozen=True)
class CardiacIntervals:
    """Physiological interval expectations at a given heart rate (seconds)."""

    rr_interval: float
    s1_s2_min: float
    s1_s2_nominal: float
    s1_s2_max: float
    s2_s1_nominal: float
    diastole_min: float
    s1_min: float
    s1_nominal: float
    s1_max: float
    s2_min: float
    s2_nominal: float
    s2_max: float
    min_feasible_cycle: float


def cardiac_intervals(bpm: float, cfg: TimelineConfig = TimelineConfig()) -> CardiacIntervals:
    """Compute Weissler systole, diastole, and sound duration bounds at *bpm*."""
    rate = float(max(bpm, 1e-6))
    rr = 60.0 / rate

    s1_s2_min = max(rr * cfg.min_s1_s2_interval_rr_fraction, cfg.min_s1_s2_interval_sec)
    expected_et_ms = cfg.weissler_ref_et_ms - cfg.weissler_slope_ms_per_bpm * (rate - cfg.weissler_ref_bpm)
    # Same as np.clip (NaN included) without NumPy's per-call overhead: this runs per span.
    s1_s2_nominal = float(min(max(expected_et_ms / 1000.0, cfg.min_s1_s2_interval_sec), cfg.s1_s2_interval_cap_sec))
    s1_s2_max = min(cfg.s1_s2_interval_cap_sec, max(s1_s2_nominal, s1_s2_min))

    s2_s1_nominal = max(0.0, rr - s1_s2_nominal)
    diastole_min = max(cfg.min_diastole_sec, s2_s1_nominal * cfg.min_diastole_nominal_frac)

    return CardiacIntervals(
        rr_interval=rr,
        s1_s2_min=s1_s2_min,
        s1_s2_nominal=s1_s2_nominal,
        s1_s2_max=s1_s2_max,
        s2_s1_nominal=s2_s1_nominal,
        diastole_min=diastole_min,
        s1_min=cfg.sound_min_sec,
        s1_nominal=cfg.sound_nominal_sec,
        s1_max=cfg.sound_max_sec,
        s2_min=cfg.sound_min_sec,
        s2_nominal=cfg.sound_nominal_sec,
        s2_max=cfg.sound_max_sec,
        min_feasible_cycle=2.0 * cfg.sound_min_sec + s1_s2_min + diastole_min,
    )
