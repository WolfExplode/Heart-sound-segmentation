"""Pure-NumPy time grids, interpolation, MAD outlier masks, and Gaussian smoothing."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .physiology import CardiacIntervals

STANDARD_DT_SEC = 0.05


def dense_time_grid(duration_sec: float, dt_sec: float = STANDARD_DT_SEC) -> np.ndarray:
    """Uniform time grid ``[0, duration_sec]`` with spacing *dt_sec*."""
    dur = float(duration_sec)
    dt = float(dt_sec)
    if not np.isfinite(dur) or dur <= 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(dt) or dt <= 0:
        dt = STANDARD_DT_SEC
    return np.arange(0.0, dur + 1e-12, dt, dtype=np.float64)


def rasterize_linear(
    t_data: np.ndarray,
    y_data: np.ndarray,
    t_grid: np.ndarray,
    *,
    fallback: Optional[float] = None,
) -> np.ndarray:
    """Piecewise-linear interpolation onto *t_grid* with constant edge extrapolation."""
    t_data = np.asarray(t_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)
    if len(t_grid) == 0:
        return np.empty(0, dtype=np.float64)
    if len(t_data) < 2 or len(t_data) != len(y_data):
        fill = np.nan if fallback is None else float(fallback)
        return np.full_like(t_grid, fill, dtype=np.float64)
    order = np.argsort(t_data)
    t = t_data[order]
    y = y_data[order]
    out = np.interp(t_grid, t, y, left=float(y[0]), right=float(y[-1])).astype(np.float64)
    if fallback is not None:
        out[~np.isfinite(out)] = float(fallback)
    return out


def dense_raster(
    times,
    values,
    n_samples: int,
    sample_rate: int,
    *,
    fallback_value: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a time series every 50 ms across ``[0, n_samples / sample_rate]``."""
    if sample_rate <= 0 or n_samples <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if fallback_value is None and (len(times) < 2 or len(times) != len(values)):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    grid = dense_time_grid(n_samples / float(sample_rate))
    result = rasterize_linear(times, values, grid, fallback=fallback_value)
    if fallback_value is not None:
        result[result <= 0] = fallback_value
    return grid, result


def interp_linear(t_query: float, t: Optional[np.ndarray], y: Optional[np.ndarray]) -> Optional[float]:
    """1-D linear interpolation with constant edge extrapolation; None if unavailable."""
    if t is None or y is None or len(t) < 2 or len(t) != len(y):
        return None
    val = float(np.interp(float(t_query), t, y, left=float(y[0]), right=float(y[-1])))
    return val if np.isfinite(val) else None


def bpm_at_time(
    t_sec: float,
    source: Optional[Tuple[np.ndarray, np.ndarray]],
    fallback_bpm: float,
) -> float:
    """Evaluate a ``(times, bpm)`` prior at *t_sec*, falling back cleanly if empty."""
    if source is None:
        return float(fallback_bpm)
    val = interp_linear(t_sec, source[0], source[1])
    if val is None or val <= 0:
        return float(fallback_bpm)
    return val


def phase_durations(
    t_mid: float,
    bpm: float,
    ivs: CardiacIntervals,
    systole_t: Optional[np.ndarray],
    systole_dur: Optional[np.ndarray],
    diastole_t: Optional[np.ndarray],
    diastole_dur: Optional[np.ndarray],
) -> Tuple[float, float, float, float]:
    """Use measured systole/diastole curves where available, Weissler nominals elsewhere."""
    systole = interp_linear(t_mid, systole_t, systole_dur)
    if systole is None:
        systole = ivs.s1_s2_nominal
    diastole = interp_linear(t_mid, diastole_t, diastole_dur)
    if diastole is None:
        rr = 60.0 / bpm if bpm > 0 else 0.75
        diastole = max(0.0, rr - systole) if ivs.s2_s1_nominal <= 0 else ivs.s2_s1_nominal
    return ivs.s1_nominal, systole, ivs.s2_nominal, diastole


def median_mad_mask_windowed(
    times_sec: np.ndarray,
    values: np.ndarray,
    half_window_sec: float,
    mad_k: float,
) -> np.ndarray:
    """Keep points within local ``median +/- mad_k * MAD`` over ``|t - t_i| <= half_window_sec``."""
    n = len(values)
    keep = np.ones(n, dtype=bool)
    t = np.asarray(times_sec, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    hw = float(half_window_sec)
    for i in range(n):
        lo = int(np.searchsorted(t, t[i] - hw, side="left"))
        hi = int(np.searchsorted(t, t[i] + hw, side="right"))
        if hi <= lo:
            continue
        window = v[lo:hi]
        med = float(np.median(window))
        mad = float(np.median(np.abs(window - med)))
        if mad > 1e-9:
            keep[i] = abs(v[i] - med) <= mad_k * mad
    return keep


def gaussian_kernel_smooth(
    t_evals: np.ndarray,
    t_data: np.ndarray,
    y_data: np.ndarray,
    sigma_sec: float,
) -> np.ndarray:
    """Chunked Gaussian kernel regression for irregular time series."""
    t_evals = np.asarray(t_evals, dtype=np.float64)
    t_data = np.asarray(t_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    n_eval = len(t_evals)
    if len(t_data) == 0 or len(t_data) != len(y_data):
        return np.zeros(n_eval, dtype=np.float64)
    sigma = float(sigma_sec)
    if not np.isfinite(sigma) or sigma <= 1e-9:
        return np.interp(t_evals, t_data, y_data, left=float(y_data[0]), right=float(y_data[-1]))
    y_out = np.empty(n_eval, dtype=np.float64)
    inv_sigma = 1.0 / sigma
    mean_y = float(np.mean(y_data))
    chunk = max(1, min(n_eval, 524288 // max(1, len(t_data))))
    for start in range(0, n_eval, chunk):
        stop = min(n_eval, start + chunk)
        d = (t_data[None, :] - t_evals[start:stop, None]) * inv_sigma
        w = np.exp(-0.5 * (d * d))
        ws = np.sum(w, axis=1)
        num = w @ y_data
        safe_ws = np.where(ws <= 1e-12, 1.0, ws)
        y_out[start:stop] = np.where(ws <= 1e-12, mean_y, num / safe_ws)
    return y_out


def clean_duration_series(
    t_raw: np.ndarray,
    d_raw: np.ndarray,
    noise_ivs: Optional[List[Tuple[int, int]]],
    sample_rate: int,
    *,
    half_window_sec: float = 10.0,
    mad_k: float = 2.0,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean sorted ``(time, duration)`` samples: clamp, drop HF noise, MAD filter, smooth."""
    if len(t_raw) == 0:
        return t_raw.copy(), d_raw.copy()

    t = np.asarray(t_raw, dtype=np.float64).copy()
    d = np.asarray(d_raw, dtype=np.float64).copy()

    if clamp_min is not None and clamp_max is not None and clamp_min < clamp_max:
        keep = np.isfinite(t) & np.isfinite(d) & (d >= clamp_min) & (d <= clamp_max)
        t, d = t[keep], d[keep]
        if len(t) == 0:
            return t, d

    if noise_ivs:
        sr = float(sample_rate)
        keep = np.ones(len(t), dtype=bool)
        for lo_samp, hi_samp in noise_ivs:
            keep &= ~((t >= lo_samp / sr) & (t < hi_samp / sr))
        t, d = t[keep], d[keep]
        if len(t) == 0:
            return t, d

    if len(t) >= 2:
        keep = median_mad_mask_windowed(t, d, half_window_sec, mad_k)
        t, d = t[keep], d[keep]
        if len(t) == 0:
            return t, d

    if len(d) >= 3:
        sigma = 1.0
        half_kern = max(1, int(math.ceil(3.0 * sigma)))
        kernel_idx = np.arange(-half_kern, half_kern + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (kernel_idx / sigma) ** 2)
        d_smooth = np.empty_like(d)
        for i in range(len(d)):
            lo = max(0, i - half_kern)
            hi = min(len(d), i + half_kern + 1)
            k_lo = lo - (i - half_kern)
            w = kernel[k_lo : k_lo + (hi - lo)]
            d_smooth[i] = float(np.dot(d[lo:hi], w) / w.sum())
        d = d_smooth

    return t, d
