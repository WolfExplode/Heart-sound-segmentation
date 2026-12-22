"""Pure vectorized S1 cycle sequence DP decoder with log-RR continuity and gap restarts."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ...config import DecoderConfig


def short_cycle_cost(intervals: np.ndarray, cfg: DecoderConfig = DecoderConfig()) -> np.ndarray:
    """Soft linear penalty discouraging implausibly short S1-to-S1 intervals below threshold."""
    if cfg.short_cycle_slope <= 0 or cfg.short_cycle_threshold_sec <= 0:
        return np.zeros_like(intervals, dtype=np.float64)
    return cfg.short_cycle_slope * np.maximum(0.0, cfg.short_cycle_threshold_sec - intervals)


def decode_cycles(
    times: np.ndarray,
    scores: np.ndarray,
    cfg: DecoderConfig = DecoderConfig(),
    *,
    interval_cost: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Select the highest-scoring S1 cycle sequence under log-RR smoothness and gap restarts."""
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=bool)
    min_rr = float(cfg.min_rr_sec)
    restart_gap = float(cfg.restart_gap_sec)
    tol = float(cfg.rr_change_tolerance)
    slope = float(cfg.rr_change_slope)
    max_cost = float(cfg.rr_change_max_cost)
    max_lookback = max(1, int(cfg.max_lookback))

    offsets = np.arange(1, max_lookback + 1)
    previous = np.arange(n)[:, None] - offsets
    restart = times.searchsorted(times - restart_gap)
    safe_prev = np.maximum(0, previous)
    intervals = times[:, None] - times[safe_prev]
    valid = (previous >= restart[:, None]) & (intervals >= min_rr)
    log_rr = np.log(np.maximum(min_rr, intervals))

    reward = scores + float(cfg.candidate_reward_bias)
    edge_reward = reward[:, None]
    if interval_cost is not None:
        edge_reward = edge_reward - interval_cost(intervals)
    elif cfg.short_cycle_slope > 0:
        edge_reward = edge_reward - short_cycle_cost(intervals, cfg)

    paths = np.full((n, len(offsets) + 1), -np.inf, dtype=np.float64)
    parent = np.zeros_like(paths, dtype=np.int64)
    prefix = [(0.0, -1, 0)]

    for i in range(n):
        paths[i, 0] = prefix[restart[i]][0] + reward[i]
        j = safe_prev[i]
        choices = paths[j].copy()
        change = np.abs(log_rr[i, :, None] - log_rr[j])
        choices[:, 1:] -= np.clip(slope * (change - tol), 0.0, max_cost)
        parent[i, 1:] = choices.argmax(axis=1)
        paths[i, 1:] = np.where(valid[i], choices.max(axis=1) + edge_reward[i], -np.inf)

        col = int(paths[i].argmax())
        best = float(paths[i, col])
        prefix.append((best, i, col) if best > prefix[-1][0] else prefix[-1])

    selected = np.zeros(n, dtype=bool)
    _, i, col = prefix[-1]
    while i >= 0:
        selected[i] = True
        if col:
            i, col = i - col, int(parent[i, col])
        else:
            _, i, col = prefix[restart[i]]
    return selected


def drop_doubled_beats(
    times: np.ndarray, selected: np.ndarray, evidence: np.ndarray, cfg: DecoderConfig = DecoderConfig(),
) -> np.ndarray:
    """Remove S2s that were decoded as extra S1s, which doubles the heart rate.

    In a true fast rhythm every beat looks equally like an S1 and comes after an equal interval. When
    every second beat is an S2, both the S1-over-S2 *evidence* and the intervals (systole, diastole)
    alternate. Each run of ``doubling_window_beats`` votes on its own beats, and a beat goes when at
    least half of the runs covering it call it the weak one.
    """
    width = int(cfg.doubling_window_beats)
    beats = np.flatnonzero(selected)
    if len(beats) < width:
        return selected
    runs = np.lib.stride_tricks.sliding_window_view(evidence[beats], width)
    gap = runs[:, 0::2].mean(axis=1) - runs[:, 1::2].mean(axis=1)
    intervals = np.lib.stride_tricks.sliding_window_view(np.diff(times[beats]), width - 1)
    first, second = np.median(intervals[:, 0::2], axis=1), np.median(intervals[:, 1::2], axis=1)
    uneven = np.abs(first - second) >= cfg.doubling_min_interval_change * (first + second)

    even = np.arange(width) % 2 == 0
    weak = np.where(
        even, (uneven & (gap < -cfg.doubling_min_gap))[:, None], (uneven & (gap > cfg.doubling_min_gap))[:, None],
    )
    covered = (np.arange(len(runs))[:, None] + np.arange(width)).ravel()
    votes = np.bincount(covered, weak.ravel().astype(float), minlength=len(beats))
    kept = selected.copy()
    kept[beats[2 * votes >= np.bincount(covered, minlength=len(beats))]] = False
    return kept


def center_selected_s1(
    selected: np.ndarray,
    envelope_peaks: np.ndarray,
    sample_rate: int,
    max_dist_sec: float = 0.09,
) -> np.ndarray:
    """Split the difference between a frame-injected S1 and a nearby envelope peak."""
    if len(selected) == 0 or len(envelope_peaks) == 0 or max_dist_sec <= 0:
        return selected
    j = envelope_peaks.searchsorted(selected)
    a = envelope_peaks[np.maximum(j - 1, 0)]
    b = envelope_peaks[np.minimum(j, len(envelope_peaks) - 1)]
    near = np.where(np.abs(selected - a) < np.abs(selected - b), a, b)
    return np.where(np.abs(selected - near) < max_dist_sec * sample_rate, (selected + near) // 2, selected).astype(np.int64)
