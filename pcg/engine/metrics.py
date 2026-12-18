"""Single-clock cardiac metrics derived strictly from canonical final S1 beats.

Computes instantaneous & smoothed BPM, recovery window, HR trends, HRR, and
windowed/global HRV (time + Lomb-Scargle frequency domain) on one unified clock.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, lombscargle

from .config import MetricsConfig
from .math_utils import (
    STANDARD_DT_SEC,
    dense_time_grid,
    gaussian_kernel_smooth,
    median_mad_mask_windowed,
    rasterize_linear,
)
from .types import MetricsResult, WindowedHrv

_LOMB_FREQS: Optional[np.ndarray] = None
_LOMB_ANGULAR: Optional[np.ndarray] = None


def _lomb_grid() -> Tuple[np.ndarray, np.ndarray]:
    global _LOMB_FREQS, _LOMB_ANGULAR
    if _LOMB_FREQS is None:
        freqs = np.linspace(0.001, 0.5, 1000, dtype=np.float64)
        angular = (2.0 * np.pi * freqs).astype(np.float64)
        # Only the VLF..HF span (0.003-0.40 Hz) is ever integrated. Each periodogram value
        # depends only on its own frequency, so evaluating just these points is exact.
        used = (freqs >= 0.003) & (freqs <= 0.40)
        _LOMB_FREQS, _LOMB_ANGULAR = freqs[used], angular[used]
    return _LOMB_FREQS, _LOMB_ANGULAR


def _lombscargle_band_powers(
    times_sec: np.ndarray, rr_ms: np.ndarray, include_vlf: bool = False,
) -> Optional[Dict[str, float]]:
    if len(times_sec) < 10 or len(rr_ms) < 10 or len(times_sec) != len(rr_ms):
        return None
    freqs, angular = _lomb_grid()
    ts = np.ascontiguousarray(np.asarray(times_sec, dtype=np.float64))
    rr = np.ascontiguousarray(np.asarray(rr_ms, dtype=np.float64))
    try:
        pgram = lombscargle(ts, rr, angular, normalize=True)
    except Exception as exc:
        logging.warning("Lomb-Scargle failed: %s", exc)
        return None

    vlf_m = (freqs >= 0.003) & (freqs < 0.04)
    lf_m = (freqs >= 0.04) & (freqs < 0.15)
    hf_m = (freqs >= 0.15) & (freqs <= 0.40)
    raw_vlf = float(np.trapezoid(pgram[vlf_m], freqs[vlf_m])) if np.any(vlf_m) else 0.0
    raw_lf = float(np.trapezoid(pgram[lf_m], freqs[lf_m])) if np.any(lf_m) else 0.0
    raw_hf = float(np.trapezoid(pgram[hf_m], freqs[hf_m])) if np.any(hf_m) else 0.0
    raw_tot = raw_vlf + raw_lf + raw_hf
    var_rr = float(np.var(rr_ms))
    if raw_tot > 1e-20 and var_rr > 0:
        scale = var_rr / raw_tot
        vlf, lf, hf, tot = raw_vlf * scale, raw_lf * scale, raw_hf * scale, var_rr
    else:
        vlf, lf, hf, tot = raw_vlf, raw_lf, raw_hf, raw_tot
    out = {
        "lf_power": lf,
        "hf_power": hf,
        "total_power": tot,
        "lf_hf_ratio": (lf / hf) if hf > 0 else 0.0,
    }
    if include_vlf:
        out["vlf_power"] = vlf
    return out


def _empty_hrv() -> WindowedHrv:
    empty = np.empty(0, dtype=np.float64)
    return WindowedHrv(time=empty, rmssdc=empty, sdnn=empty, bpm=empty)


def calculate_windowed_hrv(
    s1_peaks: np.ndarray, sample_rate: int, cfg: MetricsConfig = MetricsConfig(),
) -> WindowedHrv:
    peaks = np.asarray(s1_peaks, dtype=np.float64)
    win = int(cfg.hrv_window_size_beats)
    step = max(1, int(cfg.hrv_step_size_beats))
    if len(peaks) < win or sample_rate <= 0:
        return _empty_hrv()

    rr_sec = np.diff(peaks) / float(sample_rate)
    t_sec = peaks / float(sample_rate)
    times: List[float] = []
    rmssdcs: List[float] = []
    sdnns: List[float] = []
    bpms: List[float] = []
    lf_p: List[float] = []
    hf_p: List[float] = []
    tot_p: List[float] = []
    ratios: List[float] = []

    for i in range(0, len(rr_sec) - win + 1, step):
        w_ms = rr_sec[i : i + win] * 1000.0
        mean_rr_s = float(np.mean(w_ms)) / 1000.0
        sdnn = float(np.std(w_ms))
        rmssd = float(np.sqrt(np.mean(np.diff(w_ms) ** 2)))
        times.append(0.5 * float(t_sec[i] + t_sec[i + win]))
        rmssdcs.append(rmssd / mean_rr_s if mean_rr_s > 0 else 0.0)
        sdnns.append(sdnn)
        bpms.append(60.0 / mean_rr_s if mean_rr_s > 0 else 0.0)
        if cfg.enable_hrv_frequency_domain:
            bp = _lombscargle_band_powers(t_sec[i : i + win], w_ms, include_vlf=False)
            if bp is not None:
                lf_p.append(bp["lf_power"])
                hf_p.append(bp["hf_power"])
                tot_p.append(bp["total_power"])
                ratios.append(bp["lf_hf_ratio"])
            else:
                lf_p.append(float("nan"))
                hf_p.append(float("nan"))
                tot_p.append(float("nan"))
                ratios.append(float("nan"))

    if not times:
        return _empty_hrv()
    return WindowedHrv(
        time=np.asarray(times, dtype=np.float64),
        rmssdc=np.asarray(rmssdcs, dtype=np.float64),
        sdnn=np.asarray(sdnns, dtype=np.float64),
        bpm=np.asarray(bpms, dtype=np.float64),
        lf_power=np.asarray(lf_p, dtype=np.float64) if cfg.enable_hrv_frequency_domain else None,
        hf_power=np.asarray(hf_p, dtype=np.float64) if cfg.enable_hrv_frequency_domain else None,
        total_power=np.asarray(tot_p, dtype=np.float64) if cfg.enable_hrv_frequency_domain else None,
        lf_hf_ratio=np.asarray(ratios, dtype=np.float64) if cfg.enable_hrv_frequency_domain else None,
    )


def calculate_global_hrv_frequency(
    s1_peaks: np.ndarray, sample_rate: int, cfg: MetricsConfig = MetricsConfig(),
) -> Optional[Dict[str, float]]:
    peaks = np.asarray(s1_peaks, dtype=np.float64)
    if len(peaks) < 2 or sample_rate <= 0:
        return None
    rr_sec = np.diff(peaks) / float(sample_rate)
    rr_ms = rr_sec * 1000.0
    t_sec = peaks[:-1] / float(sample_rate)
    duration = float(t_sec[-1] - t_sec[0]) + (float(rr_sec[-1]) if len(rr_sec) else 0.0)
    if duration < cfg.hrv_global_min_duration_sec or len(rr_ms) < 20:
        return None
    return _lombscargle_band_powers(t_sec, rr_ms, include_vlf=True)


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


def _find_major_trends(
    times: np.ndarray, values: np.ndarray, min_duration: float, min_change: float, rising: bool,
) -> List[Dict[str, float]]:
    if len(times) < 2 or len(times) != len(values):
        return []
    mean_dt = float(np.nanmean(np.diff(times)))
    dist = 5 if (not np.isfinite(mean_dt) or mean_dt <= 0) else max(1, int((min_duration / 2.0) / mean_dt))
    peaks, _ = find_peaks(values, prominence=5, distance=dist)
    troughs, _ = find_peaks(-values, prominence=5, distance=dist)
    if len(peaks) == 0 or len(troughs) == 0:
        return []
    starts, ends = (troughs, peaks) if rising else (peaks, troughs)
    out: List[Dict[str, float]] = []
    for s_idx in starts:
        nxt = ends[ends > s_idx]
        if len(nxt) == 0:
            continue
        e_idx = int(nxt[0])
        dur = float(times[e_idx] - times[s_idx])
        sb, eb = float(values[s_idx]), float(values[e_idx])
        change = (eb - sb) if rising else (sb - eb)
        if dur >= min_duration and change >= min_change:
            entry: Dict[str, float] = {
                "start_time_sec": float(times[s_idx]),
                "end_time_sec": float(times[e_idx]),
                "start_bpm": sb,
                "end_bpm": eb,
                "duration_sec": dur,
                "slope_bpm_per_sec": (eb - sb) / dur,
            }
            entry["bpm_increase" if rising else "bpm_decrease"] = change
            out.append(entry)
    out.sort(key=lambda r: r["slope_bpm_per_sec"], reverse=rising)
    return out


def _steepest_slope(
    times: np.ndarray, values: np.ndarray, window_sec: float, rising: bool,
) -> Optional[Dict[str, float]]:
    if len(times) < 2 or len(times) != len(values):
        return None
    rel = times - times[0]
    if rel[-1] < window_sec:
        return None
    best_slope = 0.0
    best: Optional[Dict[str, float]] = None
    for i in range(len(rel) - 1):
        j = int(np.searchsorted(rel, rel[i] + window_sec, side="left"))
        if j >= len(rel):
            break
        dur = float(rel[j] - rel[i])
        if dur > 0:
            slope = float((values[j] - values[i]) / dur)
            if (rising and slope > best_slope) or (not rising and slope < best_slope):
                best_slope = slope
                best = {
                    "start_time_sec": float(times[i]),
                    "end_time_sec": float(times[j]),
                    "start_bpm": float(values[i]),
                    "end_bpm": float(values[j]),
                    "slope_bpm_per_sec": slope,
                    "duration_sec": dur,
                }
    return best


def calculate_hrr(times: np.ndarray, values: np.ndarray, interval_sec: float = 60.0) -> Optional[Dict[str, float]]:
    if len(times) < 2 or len(times) != len(values):
        return None
    peak_i = int(np.argmax(values))
    peak_bpm, peak_t = float(values[peak_i]), float(times[peak_i])
    check_t = peak_t + float(interval_sec)
    if check_t > float(times[-1]):
        return None
    rec_bpm = float(np.interp(check_t, times, values))
    return {
        "peak_bpm": peak_bpm,
        "peak_time_sec": peak_t,
        "recovery_bpm": rec_bpm,
        "recovery_check_time_sec": check_t,
        "hrr_value_bpm": peak_bpm - rec_bpm,
        "interval_sec": float(interval_sec),
    }


def find_recovery_window(
    times: np.ndarray, bpm_values: np.ndarray, cfg: MetricsConfig = MetricsConfig(),
) -> Tuple[Optional[float], Optional[float]]:
    """Locate peak HR and post-exertion recovery window on the canonical BPM curve."""
    if len(times) < 2 or len(bpm_values) != len(times):
        return None, None
    peak_i = int(np.argmax(bpm_values))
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
) -> Optional[MetricsResult]:
    """Compute unified BPM raster, HR trends, recovery window, and HRV from final S1 beats."""
    peaks = np.asarray(s1_peaks, dtype=np.int64)
    if len(peaks) < 2 or sample_rate <= 0:
        return None

    peak_times = peaks.astype(np.float64) / float(sample_rate)
    diffs = np.diff(peak_times)
    valid = diffs > 1e-6
    if not np.any(valid):
        return None
    instant_bpm = 60.0 / diffs[valid]
    bpm_times_raw = peak_times[1:][valid]

    t_use, b_use = bpm_times_raw, instant_bpm
    if apply_mad_filter and len(bpm_times_raw) >= 2:
        tf, bf = filter_instant_bpm_mad(bpm_times_raw, instant_bpm, cfg)
        if len(tf) > 0:
            t_use, b_use = tf, bf

    sigma = max(0.05, cfg.output_smoothing_window_sec / 3.0)
    smoothed_at_beats = gaussian_kernel_smooth(t_use, t_use, b_use, sigma) if len(t_use) else np.empty(0)

    dur = float(duration_sec) if (duration_sec and duration_sec > 0) else float(peak_times[-1])
    if len(t_use) and len(smoothed_at_beats):
        t_grid = dense_time_grid(dur, STANDARD_DT_SEC)
        smoothed_bpm = rasterize_linear(t_use, smoothed_at_beats, t_grid, fallback=float(smoothed_at_beats[0]))
    else:
        t_grid = np.empty(0, dtype=np.float64)
        smoothed_bpm = np.empty(0, dtype=np.float64)

    peak_t, rec_end = find_recovery_window(t_grid, smoothed_bpm, cfg)
    inclines = _find_major_trends(t_use, smoothed_at_beats, 10.0, 15.0, rising=True)
    declines = _find_major_trends(t_use, smoothed_at_beats, 10.0, 15.0, rising=False)
    hrr = calculate_hrr(t_use, smoothed_at_beats)
    peak_i = int(np.argmax(smoothed_at_beats)) if len(smoothed_at_beats) else 0
    peak_rec = _steepest_slope(t_use[peak_i:], smoothed_at_beats[peak_i:], 20.0, rising=False) if len(t_use) else None
    peak_ex = _steepest_slope(t_use, smoothed_at_beats, 20.0, rising=True) if len(t_use) else None

    whrv = calculate_windowed_hrv(peaks, sample_rate, cfg)
    gfreq = calculate_global_hrv_frequency(peaks, sample_rate, cfg) if cfg.enable_hrv_frequency_domain else None

    hrv_summary: Dict[str, Any] = {}
    if len(smoothed_at_beats):
        hrv_summary["avg_bpm"] = float(np.mean(smoothed_at_beats))
        hrv_summary["min_bpm"] = float(np.min(smoothed_at_beats))
        hrv_summary["max_bpm"] = float(np.max(smoothed_at_beats))
    if not whrv.empty:
        hrv_summary["avg_rmssdc"] = float(np.mean(whrv.rmssdc))
        hrv_summary["avg_sdnn"] = float(np.mean(whrv.sdnn))
        if cfg.enable_hrv_frequency_domain and whrv.lf_hf_ratio is not None:
            hrv_summary["avg_lf_power"] = _nanmean(whrv.lf_power)
            hrv_summary["avg_hf_power"] = _nanmean(whrv.hf_power)
            hrv_summary["avg_lf_hf_ratio"] = _nanmean(whrv.lf_hf_ratio)
    if gfreq is not None:
        hrv_summary["global_freq"] = gfreq

    return MetricsResult(
        bpm_times_raw=bpm_times_raw,
        instant_bpm_raw=instant_bpm,
        bpm_times=t_grid,
        smoothed_bpm=smoothed_bpm,
        bpm_summary=bpm_summary(smoothed_bpm),
        major_inclines=inclines,
        major_declines=declines,
        hrr_stats=hrr,
        peak_recovery_stats=peak_rec,
        peak_exertion_stats=peak_ex,
        windowed_hrv=whrv,
        hrv_global_freq=gfreq,
        hrv_summary=hrv_summary,
        peak_bpm_time_sec=peak_t,
        recovery_end_time_sec=rec_end,
    )
