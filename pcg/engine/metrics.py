"""Single-clock cardiac metrics derived strictly from canonical final S1 beats.

Computes instantaneous & smoothed BPM, the recovery window, and windowed/global HRV
(time + Lomb-Scargle frequency domain) on one unified clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter

from .config import MetricsConfig
from .math_utils import (
    STANDARD_DT_SEC,
    dense_time_grid,
    gaussian_kernel_smooth,
    median_mad_mask_windowed,
    piece_index,
    piece_slices,
    rasterize_linear,
    spans_cut,
)
from .types import MetricsResult, WindowedHrv

_VLF_HZ = (0.003, 0.04)
_LF_HZ = (0.04, 0.15)
_HF_HZ = (0.15, 0.40)
_GLOBAL_SEGMENT_SEC = 300.0
_MIN_SEGMENT_INTERVALS = 20


@dataclass(frozen=True)
class _RrSeries:
    """Consecutive S1-S1 intervals and which of them are trustworthy enough for HRV."""

    start: np.ndarray  # seconds
    end: np.ndarray
    rr_ms: np.ndarray
    valid: np.ndarray
    timed: np.ndarray  # both ends timed finely enough to compare with the next interval


def _rr_series(
    s1_peaks: np.ndarray, sample_rate: int, cfg: MetricsConfig, trusted: Optional[np.ndarray] = None,
    timing_error: Optional[np.ndarray] = None,
) -> _RrSeries:
    """Mark intervals usable for HRV: plausible length, close to the local median, and *trusted*.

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
    if trusted is not None:
        valid &= np.asarray(trusted, dtype=bool)
    timed = np.ones(len(rr), dtype=bool)
    if timing_error is not None:
        fine = np.asarray(timing_error) <= cfg.hrv_max_timing_error_sec
        timed = fine[:-1] & fine[1:]
    return _RrSeries(start=t[:-1], end=t[1:], rr_ms=rr * 1000.0, valid=valid, timed=timed)


def _successive_differences(rr: _RrSeries, inside: slice, cfg: MetricsConfig) -> np.ndarray:
    """Beat-to-beat changes (ms) between neighbouring valid, well-timed intervals; empty if too few are well timed.

    Mistiming one beat changes three of them, by up to twice the error, which exceeds the real change in exercise.
    """
    valid, timed = rr.valid[inside], rr.timed[inside]
    pairs = valid[:-1] & valid[1:]
    fine = pairs & timed[:-1] & timed[1:]
    if fine.sum() < cfg.hrv_min_timed_fraction * pairs.sum():
        return np.empty(0)
    return np.diff(rr.rr_ms[inside])[fine]


def _segment(rr: _RrSeries, start_sec: float, length_sec: float, cfg: MetricsConfig) -> Optional[slice]:
    """The intervals inside one time window, or None if the usable ones do not cover enough of it."""
    lo = int(np.searchsorted(rr.start, start_sec, side="left"))
    hi = int(np.searchsorted(rr.end, start_sec + length_sec, side="right"))
    if hi <= lo:
        return None
    ok = rr.valid[lo:hi]
    covered = float(np.sum(rr.rr_ms[lo:hi][ok])) / 1000.0
    if ok.sum() < _MIN_SEGMENT_INTERVALS or covered < cfg.hrv_min_valid_fraction * length_sec:
        return None
    return slice(lo, hi)


class _Waves:
    """Cosine and sine of every HRV frequency at every beat, for time windows of one length.

    A Lomb-Scargle periodogram does not depend on where time starts, so overlapping windows can share them.
    """

    def __init__(self, rr: _RrSeries, length_sec: float) -> None:
        # Four points per resolvable frequency step (1 / window length).
        self.freqs = np.arange(_VLF_HZ[0], _HF_HZ[1], 0.25 / length_sec)
        phase = np.outer(rr.end - rr.end[0], 2.0 * np.pi * self.freqs)
        self.cos, self.sin = np.cos(phase), np.sin(phase)

    def periodogram(self, y: np.ndarray, beats: np.ndarray) -> np.ndarray:
        """``scipy.signal.lombscargle`` of the values *y* at *beats* (indices)."""
        c, s, n = self.cos[beats], self.sin[beats], len(y)
        cc, cs = np.einsum("ij,ij->j", c, c) / n, np.einsum("ij,ij->j", c, s) / n
        tau = 0.5 * np.arctan2(2.0 * cs, 2.0 * cc - 1.0)  # turned by this much, cosine and sine are uncorrelated
        ct, st = np.cos(tau), np.sin(tau)
        yc, ys = y @ c / n, y @ s / n
        yc, ys = yc * ct + ys * st, ys * ct - yc * st
        cc = cc * ct * ct + 2.0 * cs * ct * st + (1.0 - cc) * st * st
        tiny = np.finfo(np.float64).epsneg
        return 0.5 * n * (yc * yc / np.maximum(cc, tiny) + ys * ys / np.maximum(1.0 - cc, tiny))


def _band_powers(
    rr: _RrSeries, start_sec: float, length_sec: float, cfg: MetricsConfig, waves: Callable[[], _Waves],
) -> Optional[Dict[str, float]]:
    """VLF/LF/HF power (ms^2) of the valid intervals inside one time window, or None if too few."""
    inside = _segment(rr, start_sec, length_sec, cfg)
    if inside is None:
        return None
    beats = inside.start + np.flatnonzero(rr.valid[inside])
    t, y = rr.end[beats], rr.rr_ms[beats]
    t = t - t[0]
    # Remove the mean and the heart-rate trend; either would leak into the low bands.
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    freqs, pgram = waves().freqs, waves().periodogram(y, beats)
    psd = 2.0 * float(t[-1]) / (len(t) - 1) * pgram  # one-sided, integrates to the variance

    def band(edges: Tuple[float, float]) -> float:
        inside = (freqs >= edges[0]) & (freqs < edges[1])
        return float(np.trapezoid(psd[inside], freqs[inside]))

    return {"vlf_power": band(_VLF_HZ), "lf_power": band(_LF_HZ), "hf_power": band(_HF_HZ)}


def _ratio(lf: float, hf: float) -> float:
    return lf / hf if hf > 0 else float("nan")


def _time_domain(rr: _RrSeries, cfg: MetricsConfig) -> Dict[str, float]:
    """SDNN, RMSSD, pNN50 and mean interval as usually defined: over five minutes, or all of a shorter recording.

    A longer recording gives the average of its five-minute segments, leaving out a last incomplete one.
    """
    if not len(rr.rr_ms):
        return {}
    first, last = float(rr.start[0]), float(rr.end[-1])
    length = min(_GLOBAL_SEGMENT_SEC, last - first)
    rows = []
    for k in range(int((last - first) // length) if length > 0 else 0):
        # A whole short recording must not lose its last interval to rounding.
        inside = _segment(rr, first + k * length, length + 1e-9, cfg)
        if inside is None:
            continue
        ms = rr.rr_ms[inside][rr.valid[inside]]
        rows.append({"mean_rr_ms": np.mean(ms), "sdnn_ms": np.std(ms)})
        diffs = _successive_differences(rr, inside, cfg)
        if len(diffs):
            rows[-1].update(rmssd_ms=np.sqrt(np.mean(diffs**2)), pnn50_pct=100.0 * np.mean(np.abs(diffs) > 50.0 + 1e-6))
    out = {}
    for key in ("mean_rr_ms", "sdnn_ms", "rmssd_ms", "pnn50_pct"):
        values = [row[key] for row in rows if key in row]
        if values:
            out[key] = float(np.mean(values))
    return out


def _empty_hrv() -> WindowedHrv:
    empty = np.empty(0, dtype=np.float64)
    return WindowedHrv(time=empty, rmssdc=empty, sdnn=empty, bpm=empty)


def calculate_windowed_hrv(
    s1_peaks: np.ndarray,
    sample_rate: int,
    cfg: MetricsConfig = MetricsConfig(),
    trusted: Optional[np.ndarray] = None,
    timing_error: Optional[np.ndarray] = None,
) -> WindowedHrv:
    """Sliding HRV; windows without enough clean intervals are NaN rather than misleading."""
    win = int(cfg.hrv_window_size_beats)
    step = max(1, int(cfg.hrv_step_size_beats))
    if len(s1_peaks) <= win or sample_rate <= 0:
        return _empty_hrv()

    rr = _rr_series(s1_peaks, sample_rate, cfg, trusted, timing_error)
    starts = np.arange(0, len(rr.rr_ms) - win + 1, step)
    # LF needs about two minutes of data, far longer than the beat window at exercise heart rates.
    freq_sec = float(cfg.hrv_frequency_window_sec)
    times = np.empty(len(starts), dtype=np.float64)
    waves = cache(lambda: _Waves(rr, freq_sec))
    rmssdc, sdnn, bpm, lf, hf, ratio = (np.full(len(starts), np.nan) for _ in range(6))

    for n, i in enumerate(starts):
        times[n] = 0.5 * (rr.start[i] + rr.end[i + win - 1])
        ok = rr.valid[i : i + win]
        if np.mean(ok) >= cfg.hrv_min_valid_fraction:
            w_ms = rr.rr_ms[i : i + win]
            mean_ms = float(np.mean(w_ms[ok]))
            diffs = _successive_differences(rr, slice(i, i + win), cfg)
            sdnn[n] = float(np.std(w_ms[ok]))
            bpm[n] = 60000.0 / mean_ms
            if len(diffs):
                rmssdc[n] = float(np.sqrt(np.mean(diffs**2))) / (mean_ms / 1000.0)
        if cfg.enable_hrv_frequency_domain:
            bp = _band_powers(rr, times[n] - 0.5 * freq_sec, freq_sec, cfg, waves)
            if bp is not None:
                lf[n], hf[n] = bp["lf_power"], bp["hf_power"]
                ratio[n] = _ratio(lf[n], hf[n])

    has_freq = bool(np.any(np.isfinite(lf)))
    if not has_freq and not np.any(np.isfinite(sdnn)):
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
    trusted: Optional[np.ndarray] = None,
) -> Optional[Dict[str, float]]:
    """Band powers averaged over the recording's clean five-minute segments."""
    if len(s1_peaks) < 2 or sample_rate <= 0:
        return None
    rr = _rr_series(s1_peaks, sample_rate, cfg, trusted)
    first, last = float(rr.start[0]), float(rr.end[-1])
    if last - first < cfg.hrv_global_min_duration_sec:
        return None
    seg = min(_GLOBAL_SEGMENT_SEC, last - first)
    waves = cache(lambda: _Waves(rr, seg))
    segments = [_band_powers(rr, first + k * seg, seg, cfg, waves) for k in range(int((last - first) // seg))]
    used = [s for s in segments if s is not None]
    if not used:
        return None
    out = {k: float(np.mean([s[k] for s in used])) for k in used[0]}
    out["total_power"] = out["vlf_power"] + out["lf_power"] + out["hf_power"]
    out["lf_hf_ratio"] = _ratio(out["lf_power"], out["hf_power"])
    return out


def usable_intervals(
    beat_times: np.ndarray, cfg: MetricsConfig = MetricsConfig(), trusted: Optional[np.ndarray] = None,
    cuts: Sequence[float] = (),
) -> np.ndarray:
    """Which of the intervals between *beat_times* (seconds) HRV counts; none across a cut."""
    used = np.zeros(max(0, len(beat_times) - 1), dtype=bool)
    for beats in piece_slices(beat_times, cuts):
        between = slice(beats.start, beats.stop - 1)
        part = None if trusted is None else trusted[between]
        used[between] = _rr_series(beat_times[beats], 1, cfg, part).valid
    return used


def calculate_hrv(
    beat_times: np.ndarray,
    cfg: MetricsConfig = MetricsConfig(),
    trusted: Optional[np.ndarray] = None,
    timing_error: Optional[np.ndarray] = None,
    cuts: Sequence[float] = (),
) -> Tuple[WindowedHrv, Optional[Dict[str, float]], Dict[str, float]]:
    """Sliding series, whole-recording band powers and summary figures from S1 times in seconds.

    *trusted* holds one flag per interval; an untrusted one is left out like a missed beat.
    *timing_error* holds the expected error of each time in seconds (see ``refine_beat_times``). It only limits the
    figures made of beat-to-beat changes; the others hardly depend on it.
    Each piece between *cuts* (seconds) is measured alone; the figures are averages weighted by its clean intervals.
    """
    times = np.asarray(beat_times, dtype=np.float64)
    if not np.any(spans_cut(times, cuts)):
        return _piece_hrv(times, cfg, trusted, timing_error)
    series, overall, summaries, weights, sizes = [], [], [], [], []
    for beats in piece_slices(times, cuts):
        between = slice(beats.start, beats.stop - 1)
        windowed, powers, summary = _piece_hrv(
            times[beats], cfg, None if trusted is None else trusted[between],
            None if timing_error is None else timing_error[beats])
        if not summary:
            continue
        series.append(windowed)
        overall.append(powers)
        summaries.append(summary)
        sizes.append(beats.stop - beats.start - 1)
        weights.append(sizes[-1] * summary["valid_interval_pct"])

    def average(rows: Sequence[Optional[Dict[str, float]]], key: str) -> Optional[float]:
        # The two percentages are shares of all intervals, the rest describe the clean ones.
        by = sizes if key.endswith("_interval_pct") else weights
        known = [(row[key], w) for row, w in zip(rows, by) if row and np.isfinite(row.get(key, np.nan)) and w > 0]
        return sum(v * w for v, w in known) / sum(w for _, w in known) if known else None

    def merged(rows: Sequence[Optional[Dict[str, float]]]) -> Dict[str, float]:
        out = {key: average(rows, key) for key in dict.fromkeys(k for row in rows if row for k in row)}
        return {key: value for key, value in out.items() if value is not None}

    powers, summary = merged(overall), merged(summaries)
    if powers:
        powers["lf_hf_ratio"] = summary["global_lf_hf_ratio"] = _ratio(powers["lf_power"], powers["hf_power"])
    return _join_windowed(series), powers or None, summary


def _join_windowed(parts: Sequence[WindowedHrv]) -> WindowedHrv:
    """The sliding series of each piece, with a NaN between them so that no line is drawn across a cut."""
    parts = [p for p in parts if not p.empty]
    if len(parts) < 2:
        return parts[0] if parts else _empty_hrv()

    def join(name: str) -> Optional[np.ndarray]:
        columns = [getattr(p, name) for p in parts]
        if all(c is None for c in columns):
            return None
        filled = [np.full(len(p), np.nan) if c is None else c for p, c in zip(parts, columns)]
        return np.concatenate([x for c in filled for x in (c, [np.nan])][:-1])

    time = [parts[0].time]
    for before, after in zip(parts, parts[1:]):
        time += [[0.5 * (before.time[-1] + after.time[0])], after.time]
    return WindowedHrv(time=np.concatenate(time), **{
        name: join(name) for name in ("rmssdc", "sdnn", "bpm", "lf_power", "hf_power", "lf_hf_ratio")})


def _piece_hrv(
    times: np.ndarray, cfg: MetricsConfig, trusted: Optional[np.ndarray], timing_error: Optional[np.ndarray],
) -> Tuple[WindowedHrv, Optional[Dict[str, float]], Dict[str, float]]:
    """``calculate_hrv`` for a recording without cuts."""
    if len(times) < 2:
        return _empty_hrv(), None, {}
    rr = _rr_series(times, 1, cfg, trusted, timing_error)
    windowed = calculate_windowed_hrv(times, 1, cfg, trusted, timing_error)
    overall = (
        calculate_global_hrv_frequency(times, 1, cfg, trusted)
        if cfg.enable_hrv_frequency_domain else None
    )
    summary: Dict[str, float] = {"valid_interval_pct": 100.0 * float(np.mean(rr.valid)), **_time_domain(rr, cfg)}
    if timing_error is not None:
        summary["timed_interval_pct"] = 100.0 * float(np.mean(rr.valid & rr.timed))
    if not windowed.empty:
        if np.any(np.isfinite(windowed.rmssdc)):
            summary["avg_rmssdc"] = _nanmean(windowed.rmssdc)
        if windowed.lf_hf_ratio is not None:
            summary["avg_lf_power"] = _nanmean(windowed.lf_power)
            summary["avg_hf_power"] = _nanmean(windowed.hf_power)
            summary["avg_lf_hf_ratio"] = _nanmean(windowed.lf_hf_ratio)
    if overall is not None:
        summary.update({f"global_{k}": v for k, v in overall.items()})
    return windowed, overall, summary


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
    *, apply_mad_filter: bool = True, cuts: Sequence[float] = (),
) -> BpmCurve:
    """Turn beat-to-beat BPM into the curve the app draws: drop outliers, smooth, and blank long gaps.

    Pieces between *cuts* (seconds) do not affect each other, and at least one grid point is blank at each cut.
    """
    if len(cuts) and len(bpm_times):
        grid = dense_time_grid(duration_sec, STANDARD_DT_SEC)
        on_grid, bpm = piece_index(grid, cuts), np.full(len(grid), np.nan)
        curves = []
        for part in piece_slices(bpm_times, cuts):
            curves.append(smooth_bpm(
                bpm_times[part], instant_bpm[part], duration_sec, cfg, apply_mad_filter=apply_mad_filter))
            here = on_grid == piece_index(bpm_times[part.start], cuts)
            bpm[here] = curves[-1].bpm[here]
        bpm[1:][np.diff(on_grid) != 0] = np.nan
        return BpmCurve(grid, bpm, *(np.concatenate([getattr(c, k) for c in curves]) for k in ("beat_times", "beat_bpm")))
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


def _doubtful(
    times: np.ndarray, peak_times: np.ndarray, support: Optional[np.ndarray], cfg: MetricsConfig,
    cuts: Sequence[float] = (),
) -> np.ndarray:
    """Which *times* fall where the beats are too doubtful to report a BPM from."""
    if support is None or len(support) != len(peak_times) - 1:
        return np.zeros(len(times), dtype=bool)
    low = (support < cfg.bpm_min_support) & ~spans_cut(peak_times, cuts)
    # Smoothing carries the doubtful beats' BPM into the curve around them.
    margin = cfg.bpm_support_margin_sec
    count = np.r_[0, np.cumsum(low)]
    edges, piece = np.r_[-np.inf, cuts, np.inf], piece_index(times, cuts)  # doubt does not reach across a cut
    first = np.searchsorted(peak_times[1:], np.maximum(np.asarray(times) - margin, edges[piece]))
    last = np.searchsorted(peak_times[:-1], np.minimum(np.asarray(times) + margin, edges[piece + 1]), side="right")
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
    beat_times: Optional[np.ndarray] = None,
    timing_error: Optional[np.ndarray] = None,
    cuts: Sequence[float] = (),
) -> Optional[MetricsResult]:
    """Compute unified BPM raster, recovery window, and HRV from final S1 beats.

    The BPM raster is NaN across stretches without beats, so nothing downstream can mistake a
    line drawn over missing data for a measurement. With *support* (see ``beat_support``), doubtful
    stretches move to ``uncertain_bpm`` and, unless they are most of the curve, do not count towards the
    BPM summary or the peak.

    HRV uses *beat_times*, the S1 sounds timed finely in seconds, and their
    *timing_error* (see ``refine_beat_times``), if given.
    It never counts an interval at a doubtful beat, however much of the recording that leaves out.

    *cuts* are the seconds at which the recording is not continuous. Nothing is measured across them.
    """
    peaks = np.asarray(s1_peaks, dtype=np.int64)
    if len(peaks) < 2 or sample_rate <= 0:
        return None

    peak_times = peaks.astype(np.float64) / float(sample_rate)
    diffs = np.diff(peak_times)
    # A longer interval is a stretch without detected beats, not a very slow heartbeat.
    valid = (diffs > 1e-6) & (diffs <= cfg.bpm_max_gap_sec) & ~spans_cut(peak_times, cuts)
    if not np.any(valid):
        return None
    instant_bpm = 60.0 / diffs[valid]
    bpm_times_raw = peak_times[1:][valid]

    dur = float(duration_sec) if (duration_sec and duration_sec > 0) else float(peak_times[-1])
    curve = smooth_bpm(bpm_times_raw, instant_bpm, dur, cfg, apply_mad_filter=apply_mad_filter, cuts=cuts)
    t_grid, smoothed_bpm = curve.grid, curve.bpm
    doubtful = _doubtful(t_grid, peak_times, support, cfg, cuts)
    uncertain_bpm = np.where(doubtful, smoothed_bpm, np.nan)
    smoothed_bpm = np.where(doubtful, np.nan, smoothed_bpm)
    reported = reported_bpm(smoothed_bpm, uncertain_bpm)
    trusted_at_beats = curve.beat_bpm
    if reported is smoothed_bpm:
        trusted_at_beats = trusted_at_beats[~_doubtful(curve.beat_times, peak_times, support, cfg, cuts)]

    peak_t, rec_end = find_recovery_window(t_grid, reported, cfg)
    if peak_t is not None:
        rec_end = min([rec_end, *(t for t in cuts if t > peak_t)])

    hrv_times = peak_times if beat_times is None else np.asarray(beat_times, dtype=np.float64)
    unsure = _doubtful(peak_times, peak_times, support, cfg, cuts)
    trusted = ~(unsure[:-1] | unsure[1:])
    whrv, gfreq, hrv = calculate_hrv(hrv_times, cfg, trusted, timing_error, cuts)
    real = ~spans_cut(peak_times, cuts)  # the time between beats on either side of a cut is not an interval

    hrv_summary: Dict[str, Any] = {}
    if len(trusted_at_beats):
        hrv_summary["avg_bpm"] = float(np.mean(trusted_at_beats))
        hrv_summary["min_bpm"] = float(np.min(trusted_at_beats))
        hrv_summary["max_bpm"] = float(np.max(trusted_at_beats))
    hrv_summary.update(hrv)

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
        rr_times=hrv_times[1:][real],
        rr_sec=np.diff(hrv_times)[real],
        rr_used=usable_intervals(hrv_times, cfg, trusted, cuts)[real],
    )
