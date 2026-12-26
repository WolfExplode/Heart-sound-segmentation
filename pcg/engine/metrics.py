"""Single-clock cardiac metrics derived strictly from canonical final S1 beats.

Computes instantaneous & smoothed BPM, the recovery window, and windowed/global HRV
(time + Lomb-Scargle frequency domain) on one unified clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import lombscargle

from .config import MetricsConfig
from .math_utils import (
    STANDARD_DT_SEC,
    dense_time_grid,
    gaussian_kernel_smooth,
    median_mad_mask_windowed,
    rasterize_linear,
)
from .rebuild import rebuild_doubtful
from .types import MetricsResult, WindowedHrv

_VLF_HZ = (0.003, 0.04)
_LF_HZ = (0.04, 0.15)
_HF_HZ = (0.15, 0.40)
_GLOBAL_SEGMENT_SEC = 300.0


@dataclass(frozen=True)
class _RrSeries:
    """Consecutive S1-S1 intervals and which of them are trustworthy enough for HRV."""

    start: np.ndarray  # seconds
    end: np.ndarray
    rr_ms: np.ndarray
    valid: np.ndarray


def _rr_series(s1_peaks: np.ndarray, sample_rate: int, cfg: MetricsConfig) -> _RrSeries:
    """Mark intervals usable for HRV: plausible length, close to the local median.

    One missed or extra beat changes RMSSD far more than real variability does,
    so such intervals are excluded instead of being averaged in.
    """
    peaks = np.asarray(s1_peaks, dtype=np.float64)
    t = peaks / float(sample_rate)
    rr = np.diff(t)
    valid = (rr >= cfg.hrv_min_rr_sec) & (rr <= cfg.hrv_max_rr_sec)
    idx = np.flatnonzero(valid)
    if len(idx):
        local = median_filter(rr[idx], size=11, mode="nearest")
        valid[idx] = np.abs(rr[idx] - local) <= cfg.hrv_max_rr_deviation * local
    return _RrSeries(start=t[:-1], end=t[1:], rr_ms=rr * 1000.0, valid=valid)


def _band_powers(rr: _RrSeries, start_sec: float, length_sec: float, cfg: MetricsConfig) -> Optional[Dict[str, float]]:
    """VLF/LF/HF power (ms^2) of the valid intervals inside one time window, or None if too few."""
    lo = int(np.searchsorted(rr.start, start_sec, side="left"))
    hi = int(np.searchsorted(rr.end, start_sec + length_sec, side="right"))
    if hi <= lo:
        return None
    ok = rr.valid[lo:hi]
    t, y = rr.end[lo:hi][ok], rr.rr_ms[lo:hi][ok]
    if len(y) < 20 or float(np.sum(y)) / 1000.0 < cfg.hrv_min_valid_fraction * length_sec:
        return None
    t = t - t[0]
    # Remove the mean and the heart-rate trend; either would leak into the low bands.
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    # Four points per resolvable frequency step (1 / window length).
    freqs = np.arange(_VLF_HZ[0], _HF_HZ[1], 0.25 / length_sec)
    pgram = lombscargle(t, y, 2.0 * np.pi * freqs)
    psd = 2.0 * float(t[-1]) / (len(t) - 1) * pgram  # one-sided, integrates to the variance

    def band(edges: Tuple[float, float]) -> float:
        inside = (freqs >= edges[0]) & (freqs < edges[1])
        return float(np.trapezoid(psd[inside], freqs[inside]))

    return {"vlf_power": band(_VLF_HZ), "lf_power": band(_LF_HZ), "hf_power": band(_HF_HZ)}


def _ratio(lf: float, hf: float) -> float:
    return lf / hf if hf > 0 else float("nan")


def _empty_hrv() -> WindowedHrv:
    empty = np.empty(0, dtype=np.float64)
    return WindowedHrv(time=empty, rmssdc=empty, sdnn=empty, bpm=empty)


def calculate_windowed_hrv(
    s1_peaks: np.ndarray,
    sample_rate: int,
    cfg: MetricsConfig = MetricsConfig(),
) -> WindowedHrv:
    """Sliding HRV; windows without enough clean intervals are NaN rather than misleading."""
    win = int(cfg.hrv_window_size_beats)
    step = max(1, int(cfg.hrv_step_size_beats))
    if len(s1_peaks) <= win or sample_rate <= 0:
        return _empty_hrv()

    rr = _rr_series(s1_peaks, sample_rate, cfg)
    starts = np.arange(0, len(rr.rr_ms) - win + 1, step)
    # LF needs about two minutes of data, far longer than the beat window at exercise heart rates.
    freq_sec = float(cfg.hrv_frequency_window_sec)
    times = np.empty(len(starts), dtype=np.float64)
    rmssdc, sdnn, bpm, lf, hf, ratio = (np.full(len(starts), np.nan) for _ in range(6))

    for n, i in enumerate(starts):
        times[n] = 0.5 * (rr.start[i] + rr.end[i + win - 1])
        ok = rr.valid[i : i + win]
        if np.mean(ok) >= cfg.hrv_min_valid_fraction:
            w_ms = rr.rr_ms[i : i + win]
            mean_ms = float(np.mean(w_ms[ok]))
            # Only differences between two neighbouring valid intervals are beat-to-beat changes.
            diffs = np.diff(w_ms)[ok[:-1] & ok[1:]]
            sdnn[n] = float(np.std(w_ms[ok]))
            bpm[n] = 60000.0 / mean_ms
            if len(diffs):
                rmssdc[n] = float(np.sqrt(np.mean(diffs**2))) / (mean_ms / 1000.0)
        if cfg.enable_hrv_frequency_domain:
            bp = _band_powers(rr, times[n] - 0.5 * freq_sec, freq_sec, cfg)
            if bp is not None:
                lf[n], hf[n] = bp["lf_power"], bp["hf_power"]
                ratio[n] = _ratio(lf[n], hf[n])

    has_freq = bool(np.any(np.isfinite(lf)))
    if not has_freq and not np.any(np.isfinite(rmssdc)):
        return _empty_hrv()
    return WindowedHrv(
        time=times,
        rmssdc=rmssdc,
        sdnn=sdnn,
        bpm=bpm,
        lf_power=lf if has_freq else None,
        hf_power=hf if has_freq else None,
        lf_hf_ratio=ratio if has_freq else None,
    )


def calculate_global_hrv_frequency(
    s1_peaks: np.ndarray,
    sample_rate: int,
    cfg: MetricsConfig = MetricsConfig(),
) -> Optional[Dict[str, float]]:
    """Band powers averaged over the recording's clean five-minute segments."""
    if len(s1_peaks) < 2 or sample_rate <= 0:
        return None
    rr = _rr_series(s1_peaks, sample_rate, cfg)
    first, last = float(rr.start[0]), float(rr.end[-1])
    if last - first < cfg.hrv_global_min_duration_sec:
        return None
    seg = min(_GLOBAL_SEGMENT_SEC, last - first)
    segments = [_band_powers(rr, first + k * seg, seg, cfg) for k in range(int((last - first) // seg))]
    used = [s for s in segments if s is not None]
    if not used:
        return None
    out = {k: float(np.mean([s[k] for s in used])) for k in used[0]}
    out["total_power"] = out["vlf_power"] + out["lf_power"] + out["hf_power"]
    out["lf_hf_ratio"] = _ratio(out["lf_power"], out["hf_power"])
    return out


def filter_instant_bpm_mad(
    bpm_times: np.ndarray, instant_bpm: np.ndarray, cfg: MetricsConfig = MetricsConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    if len(bpm_times) < 2 or len(bpm_times) != len(instant_bpm):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    t = np.asarray(bpm_times, dtype=np.float64)
    b = np.asarray(instant_bpm, dtype=np.float64)
    hw = cfg.instant_bpm_outlier_window_sec
    k = cfg.instant_bpm_outlier_mad_k
    keep1 = median_mad_mask_windowed(t, b, hw, k)
    t1, b1 = t[keep1], b[keep1]
    if len(b1) > 0:
        keep2 = median_mad_mask_windowed(t1, b1, 5.0 * hw, 2.0 * k)
        t1, b1 = t1[keep2], b1[keep2]
    return t1, b1


def _blank_gaps(t_grid: np.ndarray, bpm: np.ndarray, t_known: np.ndarray, max_gap_sec: float) -> np.ndarray:
    """NaN wherever the curve would only bridge, or extend past, known BPM by more than *max_gap_sec*."""
    right = np.searchsorted(t_known, t_grid, side="left")
    before = np.r_[-np.inf, t_known][right]  # last known time before each grid point
    after = np.r_[t_known, np.inf][right]
    interior = np.isfinite(before) & np.isfinite(after)
    distance = np.where(interior, after - before, np.minimum(t_grid - before, after - t_grid))
    on_beat = after == t_grid
    return np.where(on_beat | (distance <= max_gap_sec), bpm, np.nan)


@dataclass(frozen=True)
class BpmCurve:
    """Smoothed BPM on the standard time grid, and at the beats it was built from."""

    grid: np.ndarray
    bpm: np.ndarray  # NaN across stretches without beats
    beat_times: np.ndarray
    beat_bpm: np.ndarray


def smooth_bpm(
    bpm_times: np.ndarray, instant_bpm: np.ndarray, duration_sec: float, cfg: MetricsConfig = MetricsConfig(),
    *, apply_mad_filter: bool = True,
) -> BpmCurve:
    """Turn beat-to-beat BPM into the curve the app draws: drop outliers, smooth, and blank long gaps."""
    t_use, b_use = bpm_times, instant_bpm
    if apply_mad_filter and len(bpm_times) >= 2:
        tf, bf = filter_instant_bpm_mad(bpm_times, instant_bpm, cfg)
        if len(tf) > 0:
            t_use, b_use = tf, bf
    if not len(t_use):
        empty = np.empty(0, dtype=np.float64)
        return BpmCurve(empty, empty, empty, empty)
    at_beats = gaussian_kernel_smooth(t_use, t_use, b_use, max(0.05, cfg.output_smoothing_window_sec / 3.0))
    grid = dense_time_grid(duration_sec, STANDARD_DT_SEC)
    bpm = rasterize_linear(t_use, at_beats, grid, fallback=float(at_beats[0]))
    return BpmCurve(grid, _blank_gaps(grid, bpm, t_use, cfg.bpm_max_gap_sec), t_use, at_beats)


def beat_support(
    s1_peaks: np.ndarray, sample_rate: int, state_probs: np.ndarray, frame_rate: float,
    cfg: MetricsConfig = MetricsConfig(),
) -> np.ndarray:
    """How sure FrameNet is of its states around each S1-S1 interval, from 0.25 to 1.

    A missed or extra beat usually comes with hesitation nearby, so each interval gets the mean
    over its neighbours too.
    """
    if len(s1_peaks) < 2 or len(state_probs) == 0:
        return np.empty(0, dtype=np.float64)
    total = np.r_[0.0, np.cumsum(np.max(state_probs, axis=1), dtype=np.float64)]
    edges = np.minimum((np.asarray(s1_peaks) * (frame_rate / sample_rate)).astype(np.int64), len(state_probs) - 1)
    start, end = edges[:-1], np.maximum(edges[1:], edges[:-1] + 1)
    each = np.r_[0.0, np.cumsum((total[end] - total[start]) / (end - start))]
    half = cfg.bpm_support_window_beats // 2
    i = np.arange(len(start))
    lo, hi = np.maximum(0, i - half), np.minimum(len(i), i + half + 1)
    return (each[hi] - each[lo]) / (hi - lo)


def _doubtful(times: np.ndarray, peak_times: np.ndarray, support: Optional[np.ndarray], cfg: MetricsConfig) -> np.ndarray:
    """Which *times* fall where the beats are too doubtful to report a BPM from."""
    if support is None or len(support) != len(peak_times) - 1:
        return np.zeros(len(times), dtype=bool)
    low = support < cfg.bpm_min_support
    # Smoothing carries the doubtful beats' BPM into the curve around them.
    margin = cfg.bpm_support_margin_sec
    count = np.r_[0, np.cumsum(low)]
    first = np.searchsorted(peak_times[1:], np.asarray(times) - margin)
    last = np.searchsorted(peak_times[:-1], np.asarray(times) + margin, side="right")
    return count[np.maximum(first, last)] > count[first]


def reported_bpm(certain: np.ndarray, uncertain: Optional[np.ndarray]) -> np.ndarray:
    """The curve that figures such as the highest BPM come from.

    That is the certain part, unless it is the smaller part: a few leftover seconds do not describe a recording.
    """
    if uncertain is None or np.isfinite(certain).sum() >= np.isfinite(uncertain).sum():
        return certain
    return np.where(np.isfinite(certain), certain, uncertain)


def find_recovery_window(
    times: np.ndarray, bpm_values: np.ndarray, cfg: MetricsConfig = MetricsConfig(),
) -> Tuple[Optional[float], Optional[float]]:
    """Locate peak HR and post-exertion recovery window on the canonical BPM curve."""
    if len(times) < 2 or len(bpm_values) != len(times) or not np.any(np.isfinite(bpm_values)):
        return None, None
    peak_i = int(np.nanargmax(bpm_values))
    if float(bpm_values[peak_i]) < cfg.recovery_phase_min_peak_bpm:
        return None, None
    peak_t = float(times[peak_i])
    return peak_t, peak_t + cfg.recovery_phase_duration_sec


def bpm_summary(smoothed_bpm: Optional[np.ndarray]) -> Optional[Dict[str, float]]:
    if smoothed_bpm is None or len(smoothed_bpm) == 0:
        return None
    arr = np.asarray(smoothed_bpm, dtype=np.float64)
    fin = np.isfinite(arr)
    if not np.any(fin):
        return None
    first = int(np.argmax(fin))
    return {
        "start_bpm": float(arr[first]),
        "min_bpm": float(np.nanmin(arr)),
        "max_bpm": float(np.nanmax(arr)),
    }


def _nanmean(arr: Optional[np.ndarray]) -> Optional[float]:
    if arr is None or len(arr) == 0:
        return None
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if len(fin) else float("nan")


def calculate_metrics(
    s1_peaks: np.ndarray,
    sample_rate: int,
    duration_sec: float,
    cfg: MetricsConfig = MetricsConfig(),
    *,
    apply_mad_filter: bool = True,
    support: Optional[np.ndarray] = None,
    s1_prob: Optional[np.ndarray] = None,
    frame_rate: float = 100.0,
) -> Optional[MetricsResult]:
    """Compute unified BPM raster, recovery window, and HRV from final S1 beats.

    The BPM raster is NaN across stretches without beats, so nothing downstream can mistake a
    line drawn over missing data for a measurement. With *support* (see ``beat_support``), doubtful
    stretches move to ``uncertain_bpm`` and, unless they are most of the curve, do not count towards the
    BPM summary or the peak. With FrameNet's *s1_prob* too, they are estimated afresh (see ``rebuild``).
    """
    peaks = np.asarray(s1_peaks, dtype=np.int64)
    if len(peaks) < 2 or sample_rate <= 0:
        return None

    peak_times = peaks.astype(np.float64) / float(sample_rate)
    diffs = np.diff(peak_times)
    # A longer interval is a stretch without detected beats, not a very slow heartbeat.
    valid = (diffs > 1e-6) & (diffs <= cfg.bpm_max_gap_sec)
    if not np.any(valid):
        return None
    instant_bpm = 60.0 / diffs[valid]
    bpm_times_raw = peak_times[1:][valid]

    dur = float(duration_sec) if (duration_sec and duration_sec > 0) else float(peak_times[-1])
    curve = smooth_bpm(bpm_times_raw, instant_bpm, dur, cfg, apply_mad_filter=apply_mad_filter)
    t_grid, smoothed_bpm = curve.grid, curve.bpm
    doubtful = _doubtful(t_grid, peak_times, support, cfg)
    if s1_prob is not None:
        smoothed_bpm = rebuild_doubtful(
            t_grid, smoothed_bpm, doubtful, bpm_times_raw, instant_bpm, s1_prob, frame_rate, cfg.bpm_support_margin_sec)
    uncertain_bpm = np.where(doubtful, smoothed_bpm, np.nan)
    smoothed_bpm = np.where(doubtful, np.nan, smoothed_bpm)
    reported = reported_bpm(smoothed_bpm, uncertain_bpm)
    trusted_at_beats = curve.beat_bpm
    if reported is smoothed_bpm:
        trusted_at_beats = trusted_at_beats[~_doubtful(curve.beat_times, peak_times, support, cfg)]

    peak_t, rec_end = find_recovery_window(t_grid, reported, cfg)

    whrv = calculate_windowed_hrv(peaks, sample_rate, cfg)
    gfreq = (
        calculate_global_hrv_frequency(peaks, sample_rate, cfg)
        if cfg.enable_hrv_frequency_domain else None
    )

    hrv_summary: Dict[str, Any] = {}
    if len(trusted_at_beats):
        hrv_summary["avg_bpm"] = float(np.mean(trusted_at_beats))
        hrv_summary["min_bpm"] = float(np.min(trusted_at_beats))
        hrv_summary["max_bpm"] = float(np.max(trusted_at_beats))
        hrv_summary["valid_interval_pct"] = 100.0 * float(np.mean(_rr_series(peaks, sample_rate, cfg).valid))
    if not whrv.empty:
        hrv_summary["avg_rmssdc"] = _nanmean(whrv.rmssdc)
        hrv_summary["avg_sdnn"] = _nanmean(whrv.sdnn)
        if cfg.enable_hrv_frequency_domain and whrv.lf_hf_ratio is not None:
            hrv_summary["avg_lf_power"] = _nanmean(whrv.lf_power)
            hrv_summary["avg_hf_power"] = _nanmean(whrv.hf_power)
            hrv_summary["avg_lf_hf_ratio"] = _nanmean(whrv.lf_hf_ratio)
    if gfreq is not None:
        hrv_summary.update({f"global_{k}": v for k, v in gfreq.items()})

    return MetricsResult(
        bpm_times_raw=bpm_times_raw,
        instant_bpm_raw=instant_bpm,
        bpm_times=t_grid,
        smoothed_bpm=smoothed_bpm,
        bpm_summary=bpm_summary(reported),
        windowed_hrv=whrv,
        hrv_global_freq=gfreq,
        hrv_summary=hrv_summary,
        peak_bpm_time_sec=peak_t,
        recovery_end_time_sec=rec_end,
        uncertain_bpm=uncertain_bpm,
    )
