"""A better guess at the BPM where the beats are doubtful.

There the middle one of three estimates is used, so that one going wrong is outvoted: the ordinary curve through the
beats, a trend that ignores beats out of line with it, and the tempo at which FrameNet's S1 probability repeats, for
which no beat has to be picked at all. The settings were chosen on recordings from sources the networks had not heard.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

_TREND_START_SEC = 5.0  # half-width of the running median the trend starts from
_TREND_STIFFNESS = 1.0
_TREND_SCALE = 0.10  # beats further than this from the trend (in log BPM) quickly lose influence
_TREND_ROUNDS = 8
_PERIOD_SEC = (0.28, 2.0)
_TEMPO_WINDOW_SEC = 7.0
_TEMPO_STEP_SEC = 0.5
_LONG_PERIOD_COST = 0.08  # two beats repeat as well as one does, so prefer the shorter period
_TEMPO_CHANGE_COST = 10.0
_TEMPO_CHANGE_MOST = 0.3


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, 0.5 * total[-1])])


def robust_trend(times: np.ndarray, bpm: np.ndarray) -> np.ndarray:
    """The smooth BPM path that most of the time agrees with, at each of *times*.

    Intervals count by their length; otherwise doubled beats would outvote right ones by their number.
    """
    x = np.log(bpm)
    length = 60.0 / bpm
    first = np.searchsorted(times, times - _TREND_START_SEC)
    last = np.searchsorted(times, times + _TREND_START_SEC, side="right")
    y = np.array([_weighted_median(x[a:b], length[a:b]) for a, b in zip(first, last)])
    if len(x) < 2:
        return np.exp(y)
    stiffness = _TREND_STIFFNESS / np.maximum(np.diff(times), 0.25)
    for _ in range(_TREND_ROUNDS):
        weight = length / np.median(length) / (1.0 + ((x - y) / _TREND_SCALE) ** 2) ** 2 + 1e-6
        diagonal = weight.copy()
        diagonal[:-1] += stiffness
        diagonal[1:] += stiffness
        y = solveh_banded(np.vstack([np.r_[0.0, -stiffness], diagonal]), weight * x)
    return np.exp(y)


def repeating_tempo(s1_prob: np.ndarray, frame_rate: float, grid: np.ndarray) -> np.ndarray:
    """BPM on *grid* from how the S1 probability repeats, as the steadiest path through its autocorrelation."""
    x = np.asarray(s1_prob, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    lags = np.arange(int(round(_PERIOD_SEC[0] * frame_rate)), int(round(_PERIOD_SEC[1] * frame_rate)))
    lags = lags[lags < n - 5]
    if not len(lags):
        return np.full(len(grid), np.nan)
    half = int(round(0.5 * _TEMPO_WINDOW_SEC * frame_rate))
    centers = np.arange(0, n, max(1, int(round(_TEMPO_STEP_SEC * frame_rate))))

    def local_mean(values: np.ndarray, shift: int) -> np.ndarray:
        total = np.r_[0.0, np.cumsum(values)]
        lo = np.clip(centers - shift - half, 0, n - 1)
        hi = np.maximum(np.clip(centers - shift + half, 0, n), lo + 1)
        return (total[hi] - total[lo]) / (hi - lo)

    score = np.stack([local_mean(np.r_[x[:-lag] * x[lag:], np.zeros(lag)], lag // 2) for lag in lags.tolist()], axis=1)
    score /= (local_mean(x * x, 0) + 1e-6)[:, None]
    period = np.log(lags)
    score -= _LONG_PERIOD_COST * (period - period[0])
    change = _TEMPO_CHANGE_COST * np.minimum(np.abs(period[:, None] - period), _TEMPO_CHANGE_MOST)

    best = score[0]
    came_from = np.zeros(score.shape, dtype=np.int64)
    for i in range(1, len(centers)):
        options = best[:, None] - change
        came_from[i] = options.argmax(axis=0)
        best = options.max(axis=0) + score[i]
    path = np.empty(len(centers), dtype=np.int64)
    path[-1] = int(best.argmax())
    for i in range(len(centers) - 1, 0, -1):
        path[i - 1] = came_from[i, path[i]]
    return np.interp(grid, centers / frame_rate, 60.0 * frame_rate / lags[path])


def rebuild_doubtful(
    grid: np.ndarray, bpm: np.ndarray, doubtful: np.ndarray, beat_times: np.ndarray, beat_bpm: np.ndarray,
    s1_prob: np.ndarray, frame_rate: float, blend_sec: float,
) -> np.ndarray:
    """*bpm* with its *doubtful* stretches replaced, easing in over *blend_sec* so the curve does not jump."""
    if not doubtful.any() or len(beat_times) < 4:
        return bpm
    trend = np.interp(grid, beat_times, robust_trend(beat_times, beat_bpm))
    tempo = repeating_tempo(s1_prob, frame_rate, grid)
    middle = np.median(np.stack([bpm, trend, np.where(np.isfinite(tempo), tempo, trend)]), axis=0)
    sure = grid[~doubtful]
    share = np.ones(len(grid))
    if len(sure) and blend_sec > 0:
        i = np.searchsorted(sure, grid)
        distance = np.minimum(np.abs(grid - sure[np.maximum(i - 1, 0)]), np.abs(sure[np.minimum(i, len(sure) - 1)] - grid))
        share = np.minimum(distance / blend_sec, 1.0)
    return np.where(doubtful, bpm + share * (middle - bpm), bpm)
