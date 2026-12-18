"""Named, schema-checked feature tables for heuristic-free S1 scoring and S2 delay regression.

Every column has an explicit, deterministic name validated against the model's stored
``feature_names`` array on inference — zero heuristic ``incumbent`` dependencies and
zero silent positional column drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import correlate

from ...config import DecoderConfig
from .fingerprint import recording_fingerprint_scores

S2_LAGS = 60  # 0..590 ms at 10 ms (100 Hz) spacing


@dataclass(frozen=True)
class FeatureTable:
    """Explicitly named 2-D float32 feature matrix shared between training and inference."""

    values: np.ndarray
    names: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != len(self.names):
            raise ValueError(
                f"FeatureTable shape {self.values.shape} does not match {len(self.names)} names"
            )


def frame_peak_features(
    times: np.ndarray,
    frame_probs: Optional[np.ndarray],
    frame_rate: int = 100,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """7 per-candidate FrameNet features: local S1/S2 maxima, log contrast, and +/-2 neighbors."""
    names = (
        "frame_s1_max",
        "frame_s2_max",
        "frame_log_contrast",
        "frame_s1_prev2",
        "frame_s1_prev1",
        "frame_s1_next1",
        "frame_s1_next2",
    )
    n = len(times)
    if frame_probs is None or len(frame_probs) == 0 or n == 0:
        return np.full((n, 7), np.nan, dtype=np.float64), names
    frame = np.clip(np.rint(np.asarray(times) * frame_rate).astype(int), 0, len(frame_probs) - 1)
    near = np.clip(frame[:, None] + np.arange(-4, 5), 0, len(frame_probs) - 1)  # +/- 40 ms
    s1 = frame_probs[near, 1].max(axis=1)
    s2 = frame_probs[near, 2].max(axis=1)
    contrast = np.log((s1 + 1e-4) / (s2 + 1e-4))
    idx = np.arange(n)
    neighbors = [s1[np.clip(idx + k, 0, n - 1)] for k in (-2, -1, 1, 2)]
    return np.column_stack([s1, s2, contrast, *neighbors]), names


def local_frame_period(frame_probs: np.ndarray, frame_rate: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate local S1 cardiac period (in frames) via 8-second sliding autocorrelation."""
    ticks = np.arange(0, len(frame_probs), frame_rate)
    if len(ticks) == 0:
        return ticks, np.zeros(0, dtype=np.float64)
    lo, hi = round(0.25 * frame_rate), round(1.60 * frame_rate)
    half = 4 * frame_rate
    s1 = frame_probs[:, 1].astype(np.float64)
    periods = np.zeros(len(ticks), dtype=np.float64)

    # Ticks whose window lies fully inside the recording: all windows at once, and only the
    # lags the search reads (0 and lo..hi-1) rather than the full autocorrelation.
    full = (ticks >= half) & (ticks + half <= len(s1))
    fi = np.flatnonzero(full)
    if len(fi) and hi > lo:
        win = sliding_window_view(s1, 2 * half)[ticks[fi] - half]
        flat = np.ptp(win, axis=1) == 0
        x = win - win.mean(axis=1, keepdims=True)
        width = 2 * half
        ac0 = np.einsum("ij,ij->i", x, x)
        ac = np.empty((len(fi), hi - lo), dtype=np.float64)
        for j, lag in enumerate(range(lo, hi)):
            ac[:, j] = np.einsum("ij,ij->i", x[:, : width - lag], x[:, lag:])
        peak = ac.argmax(axis=1)
        good = ~flat & (ac0 != 0) & (ac[np.arange(len(fi)), peak] > 0.15 * ac0)
        periods[fi] = np.where(good, lo + peak, 0)

    # Edge ticks with a truncated window.
    for i in np.flatnonzero(~full):
        t = ticks[i]
        x = s1[max(0, t - half) : t + half]
        if np.ptp(x) == 0:
            continue
        x = x - x.mean()
        ac = correlate(x, x, mode="full")[len(x) - 1 :]
        if len(ac) <= lo or ac[0] == 0:
            continue
        peak = lo + int(ac[lo:hi].argmax())
        periods[i] = peak if ac[peak] > 0.15 * ac[0] else 0
    return ticks, median_filter(periods, size=3, mode="nearest")


def directional_rhythm_evidence(
    times: np.ndarray,
    frame_probs: Optional[np.ndarray],
    frame_rate: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(sym_s1_support, dir_s1_support, dir_s2_opposition)`` projected by local period."""
    n = len(times)
    zeros = np.zeros(n, dtype=np.float64)
    if frame_probs is None or len(frame_probs) == 0 or n == 0:
        return zeros, zeros, zeros

    frames = np.clip(np.rint(times * frame_rate).astype(int), 0, len(frame_probs) - 1)
    ticks, periods = local_frame_period(frame_probs, frame_rate)
    valid_p = periods > 0
    if not np.any(valid_p):
        return zeros, zeros, zeros

    near_s1 = maximum_filter1d(frame_probs[:, 1], 9, mode="nearest")
    near_pair = maximum_filter1d(frame_probs[:, 1:3], 9, axis=0, mode="nearest")

    # Symmetric projection from local period at current frame
    rr_here = np.rint(np.interp(frames, ticks, periods)).astype(int)
    pos = frames[:, None] + rr_here[:, None] * np.array([-1, 1])
    ok = (rr_here[:, None] > 0) & (pos >= 0) & (pos < len(near_s1))
    sym_s1 = np.where(ok, near_s1[pos.clip(0, len(near_s1) - 1)], 0.0).mean(axis=1)

    # Directional projection using period 1.5s to the left and right (tracks tempo transitions)
    dir_res = np.zeros((n, 2), dtype=np.float64)
    for sign in (-1, 1):
        per = np.interp(frames + sign * 1.5 * frame_rate, ticks[valid_p], periods[valid_p])
        proj = frames + sign * np.rint(per).astype(int)
        inside = (proj >= 0) & (proj < len(frame_probs))
        dir_res[inside] += near_pair[proj[inside]]
    dir_res *= 0.5
    return sym_s1, dir_res[:, 0], dir_res[:, 1]


def _rhythm_features(
    times: np.ndarray,
    level: np.ndarray,
    shape: np.ndarray,
    gaps: dict,
) -> Tuple[List[np.ndarray], List[str]]:
    n = len(times)
    index = np.arange(n)
    last = n - 1
    before, after = gaps[-1], gaps[1]
    cols: List[np.ndarray] = []
    names: List[str] = []

    for offset in (-2, -1, 1, 2):
        tag = f"m{abs(offset)}" if offset < 0 else f"p{offset}"
        other = np.clip(index + offset, 0, last)
        cols.extend((before[other], after[other]))
        names.extend((f"nbr_{tag}_gap_before", f"nbr_{tag}_gap_after"))
        diff_shape = (shape - shape[other]).T
        for si, row in enumerate(diff_shape):
            cols.append(row)
            names.append(f"nbr_{tag}_shape_diff_{si}")

    costs = []
    cost_tags = []
    for offset, period in gaps.items():
        tag = f"m{abs(offset)}" if offset < 0 else f"p{offset}"
        cost = np.zeros(n, dtype=np.float64)
        for cycles in (-2, -1, 1, 2):
            expected = times + cycles * period
            right = np.minimum(times.searchsorted(expected), last)
            near = np.stack((np.maximum(0, right - 1), right))
            timing = np.abs(times[near] - expected) / np.maximum(period, 0.18)
            amp = np.abs(level[near] - level)
            morph = np.mean(np.abs(shape[near] - shape), axis=2)
            cost += np.min(
                np.minimum(4.0, 8.0 * timing) + 0.35 * np.minimum(3.0, amp) + 0.30 * np.minimum(3.0, morph),
                axis=0,
            )
        costs.append(np.where((period < 0.20) | (period > 1.65), 20.0, cost))
        cost_tags.append(f"cycle_cost_{tag}")

    best_period = np.stack(list(gaps.values()))[np.argmin(costs, axis=0), index]
    local_period = median_filter(best_period, size=13, mode="nearest")
    denom = np.maximum(0.18, local_period)
    cols.extend((local_period, before / denom, after / denom, *costs))
    names.extend(("local_cycle_period", "gap_before_norm", "gap_after_norm", *cost_tags))

    for direction in (-1, 1):
        dtag = "prev" if direction < 0 else "next"
        expected = times + direction * local_period
        right = np.minimum(times.searchsorted(expected), last)
        left = np.maximum(0, right - 1)
        res_r = times[right] - times - direction * local_period
        res_l = times[left] - times - direction * local_period
        other = np.where(np.abs(res_l) < np.abs(res_r), left, right)
        cols.extend((level[other] - level, (times[other] - times - direction * local_period) / denom))
        names.extend((f"proj_{dtag}_level_diff", f"proj_{dtag}_time_resid"))
    return cols, names


def _spectral_phase_features(
    times: np.ndarray,
    spectrogram: np.ndarray,
    frame_s1_s2: np.ndarray,
    frame_rate: int,
) -> Tuple[List[np.ndarray], List[str]]:
    n = len(times)
    frames = np.clip(np.rint(times * frame_rate).astype(int), 0, max(0, len(spectrogram) - 1))
    idx = np.arange(n)
    cols: List[np.ndarray] = []
    names: List[str] = []

    def _sample(offsets: np.ndarray) -> np.ndarray:
        return spectrogram[np.clip(frames[:, None] + offsets, 0, len(spectrogram) - 1)].mean(axis=1)

    centre = _sample(np.arange(-2, 3))
    attack = _sample(np.arange(-8, -3))
    decay = _sample(np.arange(4, 9))

    band_blocks = []
    for win_name, mat in (("centre", centre), ("attack", attack), ("decay", decay)):
        splits = np.array_split(mat, 3, axis=1)
        for bi, chunk in enumerate(splits):
            col = chunk.mean(axis=1)
            band_blocks.append(col)
            cols.append(col)
            names.append(f"spec_{win_name}_b{bi}")

    shape = np.column_stack(band_blocks)  # (n, 9)
    aligned = np.clip(idx[:, None] + np.arange(-6, 7, 2), 0, n - 1)
    contrast = np.column_stack((shape, frame_s1_s2))  # (n, 11)

    for step in (-2, -1, 1, 2):
        tag = f"m{abs(step)}" if step < 0 else f"p{step}"
        other = np.clip(idx + step, 0, n - 1)
        gap = np.abs(times - times[other])
        spec_dist = np.mean(np.abs(centre - centre[other]), axis=1)
        cols.extend((gap, frame_s1_s2[other, 0], frame_s1_s2[other, 1], spec_dist))
        names.extend((f"ph_{tag}_gap", f"ph_{tag}_s1", f"ph_{tag}_s2", f"ph_{tag}_spec_l1"))
        if abs(step) == 1:
            typical = np.median(gap[aligned], axis=1)
            spread = np.median(np.abs(gap[aligned] - typical[:, None]), axis=1)
            cols.extend((typical, spread))
            names.extend((f"ph_{tag}_gap_med", f"ph_{tag}_gap_mad"))
            sdiff = shape - shape[other]
            for j in range(sdiff.shape[1]):
                cols.append(sdiff[:, j])
                names.append(f"ph_{tag}_shape_diff_{j}")
            pdiff = np.median((contrast - contrast[other])[aligned], axis=1)
            for j in range(pdiff.shape[1]):
                cols.append(pdiff[:, j])
                names.append(f"ph_{tag}_parity_med_diff_{j}")
    return cols, names


def _acoustic_context_features(
    times: np.ndarray, spectrogram: np.ndarray, frame_rate: int,
) -> Tuple[List[np.ndarray], List[str]]:
    """4-band local background floor, spread, and peak contrast over +/- 1 s."""
    splits = np.array_split(spectrogram, 4, axis=1)
    bands = np.column_stack([s.mean(axis=1) for s in splits])
    frames = np.clip(np.rint(times * frame_rate).astype(int), 0, len(spectrogram) - 1)

    def _sample(offsets: np.ndarray) -> np.ndarray:
        return bands[np.clip(frames[:, None] + offsets, 0, len(bands) - 1)]

    bg = _sample(np.r_[-100:-9:3, 10:101:3])
    low, high = np.percentile(bg, [20, 80], axis=1)
    peak = _sample(np.arange(-3, 4)).max(axis=1)

    cols: List[np.ndarray] = []
    names: List[str] = []
    for b in range(4):
        cols.extend((low[:, b], high[:, b] - low[:, b], peak[:, b] - low[:, b]))
        names.extend((f"ctx_b{b}_low", f"ctx_b{b}_spread", f"ctx_b{b}_contrast"))
    return cols, names


def build_s1_features(
    peaks: np.ndarray,
    envelope: np.ndarray,
    sample_rate: int,
    spectrogram: np.ndarray,
    frame_probs: Optional[np.ndarray],
    *,
    frame_rate: int = 100,
    cfg: DecoderConfig = DecoderConfig(),
) -> FeatureTable:
    """Build the complete named heuristic-free S1 candidate FeatureTable."""
    peaks = np.asarray(peaks, dtype=np.int64)
    n = len(peaks)
    times = peaks.astype(np.float64) / float(sample_rate)
    idx = np.arange(n)
    amp = np.asarray(envelope[peaks], dtype=np.float64)
    local_med = median_filter(amp, size=15, mode="nearest") if n else amp
    floor = max((float(amp.max()) if n else 0.0) * 1e-8, np.finfo(float).tiny)
    level = np.log((amp + floor) / (local_med + floor))

    cols: List[np.ndarray] = [level]
    names: List[str] = ["env_rel_level"]

    gaps = {}
    for offset in (-3, -2, -1, 1, 2, 3):
        tag = f"m{abs(offset)}" if offset < 0 else f"p{offset}"
        other = np.clip(idx + offset, 0, max(0, n - 1))
        iv = np.abs(times - times[other]) if n else np.empty(0)
        gaps[offset] = iv
        ratio = np.log((amp + floor) / (amp[other] + floor)) if n else np.empty(0)
        med_iv = median_filter(iv, size=13, mode="nearest") if n else iv
        cols.extend((iv, ratio, med_iv))
        names.extend((f"gap_{tag}", f"amp_log_ratio_{tag}", f"gap_med_{tag}"))

    aligned = np.clip(idx[:, None] + np.arange(-4, 5, 2), 0, max(0, n - 1))
    typical_level = np.median(level[aligned], axis=1) if n else np.empty(0)
    cols.append(typical_level)
    names.append("parity_med_level")
    for step in (-1, 1):
        tag = "prev" if step < 0 else "next"
        cols.append(np.median(gaps[step][aligned], axis=1) if n else np.empty(0))
        names.append(f"parity_med_gap_{tag}")

    shape_offsets = (-0.06, -0.03, -0.015, 0.015, 0.03, 0.06)
    shape_cols = []
    for sec in shape_offsets:
        pos = np.clip(peaks + int(round(sec * sample_rate)), 0, max(0, len(envelope) - 1))
        scol = np.log((envelope[pos] + floor) / (amp + floor)) if n else np.empty(0)
        shape_cols.append(scol)
        cols.append(scol)
        names.append(f"env_shape_{int(round(sec * 1000)):+d}ms")

    r_cols, r_names = _rhythm_features(times, level, np.column_stack(shape_cols), gaps)
    cols.extend(r_cols)
    names.extend(r_names)

    ev_mat, ev_names = frame_peak_features(times, frame_probs, frame_rate)
    for j, ename in enumerate(ev_names):
        cols.append(ev_mat[:, j])
        names.append(ename)

    ph_cols, ph_names = _spectral_phase_features(times, spectrogram, ev_mat[:, :2], frame_rate)
    cols.extend(ph_cols)
    names.extend(ph_names)

    ctx_cols, ctx_names = _acoustic_context_features(times, spectrogram, frame_rate)
    cols.extend(ctx_cols)
    names.extend(ctx_names)

    # Recording-level certainty percentiles + spectral fingerprint + directional rhythm evidence
    if n > 0 and frame_probs is not None and len(frame_probs) > 0:
        pcts = np.percentile(ev_mat[:, :2], [25, 50, 75, 90], axis=0).ravel()
        fp_proj = recording_fingerprint_scores(times, spectrogram, frame_probs, frame_rate=frame_rate, cfg=cfg)
        sym_s1, dir_s1, dir_s2 = directional_rhythm_evidence(times, frame_probs, frame_rate)
    else:
        pcts = np.full(8, np.nan)
        fp_proj = np.zeros(n, dtype=np.float64)
        sym_s1 = dir_s1 = dir_s2 = np.zeros(n, dtype=np.float64)

    for p_label, val in zip(
        ("rec_s1_p25", "rec_s2_p25", "rec_s1_p50", "rec_s2_p50", "rec_s1_p75", "rec_s2_p75", "rec_s1_p90", "rec_s2_p90"),
        pcts,
    ):
        cols.append(np.full(n, float(val), dtype=np.float64))
        names.append(p_label)

    cols.extend((fp_proj, sym_s1, dir_s1, dir_s2, dir_s1 - dir_s2))
    names.extend(("rec_spectral_fingerprint", "rhythm_sym_s1", "rhythm_dir_s1", "rhythm_dir_s2", "rhythm_dir_contrast"))

    mat = np.column_stack(cols).astype(np.float32) if n else np.zeros((0, len(names)), dtype=np.float32)
    return FeatureTable(values=mat, names=tuple(names))


def build_s2_cycle_features(
    s1_peaks: np.ndarray,
    envelope: np.ndarray,
    sample_rate: int,
    frame_probs: np.ndarray,
    *,
    frame_rate: int = 100,
) -> FeatureTable:
    """Named cycle-conditioned features for predicting S1 -> S2 delay (seconds)."""
    s1 = np.asarray(s1_peaks, dtype=np.int64)
    n_cycles = max(0, len(s1) - 1)
    names = (
        tuple(f"s2_prob_lag_{k * 10}ms" for k in range(S2_LAGS))
        + tuple(f"s2_prob_med9_lag_{k * 10}ms" for k in range(S2_LAGS))
        + ("cycle_rr_sec",)
        + tuple(f"env_norm_lag_{k * 10}ms" for k in range(S2_LAGS))
    )
    if n_cycles == 0:
        return FeatureTable(values=np.zeros((0, len(names)), dtype=np.float32), names=names)

    lag = np.arange(S2_LAGS)
    f_idx = np.rint(s1 * (frame_rate / float(sample_rate))).astype(int)[:, None] + lag
    s2_padded = np.r_[frame_probs[:, 2], 0.0]
    trace_all = s2_padded[np.clip(f_idx, 0, len(frame_probs))]
    med_all = median_filter(trace_all, size=(9, 1), mode="nearest")

    s_idx = s1[:-1, None] + np.rint(lag * (sample_rate / float(frame_rate))).astype(int)
    env_padded = np.r_[envelope, 0.0]
    amp = env_padded[np.clip(s_idx, 0, len(envelope))]
    scale = amp.max(axis=1, keepdims=True)
    amp_norm = amp / np.where(scale > 0, scale, 1.0)
    rr_sec = np.diff(s1) / float(sample_rate)

    mat = np.column_stack((trace_all[:-1], med_all[:-1], rr_sec, amp_norm)).astype(np.float32)
    return FeatureTable(values=mat, names=names)
