"""Decode FrameNet's four-state probabilities into heartbeats.

Every stretch between two possible S1s is scored by how well it reads as one S1 -> systole -> S2 ->
diastole cycle. The best chain of cycles wins, less a cost for each abrupt change of tempo. That cost
stops an S2 from passing as an extra S1, because systole and diastole would then alternate as if the
heart rate jumped back and forth at every beat.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .config import DecoderConfig

_SMOOTH_FRAMES = 5  # P(S1) smoothing before looking for peaks
_MIN_SPACING_FRAMES = 8  # between possible S1s
_MIN_LOG_PROB = -12.0  # so one frame cannot veto a path
_CHAIN = (0, 1, 2, 3, 0)  # STATES visited from one S1 to the next


def _possible_s1(log_probs: np.ndarray, cfg: DecoderConfig) -> np.ndarray:
    p = np.exp(log_probs[:, 0])
    smooth = uniform_filter1d(p, _SMOOTH_FRAMES, mode="constant") + 1e-6 * p  # p breaks ties
    padded = np.concatenate([[0.0], smooth, [0.0]])  # so a peak on the edge counts
    return find_peaks(padded, height=cfg.candidate_min_prob, distance=_MIN_SPACING_FRAMES)[0] - 1


def _cycle_scores(fit: np.ndarray, starts: np.ndarray, reach: int) -> Tuple[np.ndarray, ...]:
    """Best one-cycle path from each start to every later frame within *reach*.

    Returns ``scores[lag, i]``, the back-pointers ``moved[lag, i, step]``, and for a chain that ends at
    start *i*, the score of what follows (``tail[i]``, which runs for ``last[i]`` frames).
    """
    n = len(starts)
    last = np.minimum(reach, len(fit) - 1 - starts)
    padded = np.vstack([fit, np.full((reach + 1, fit.shape[1]), -1e6, dtype=np.float32)])[:, _CHAIN]
    best = np.full((n, len(_CHAIN)), -np.inf, dtype=np.float32)
    best[:, 0] = 0.0
    scores = np.full((reach + 1, n), -np.inf, dtype=np.float32)
    moved = np.zeros((reach + 1, n, len(_CHAIN)), dtype=bool)
    tail = np.zeros(n, dtype=np.float32)
    for lag in range(1, reach + 1):
        moved[lag, :, 1:] = best[:, :-1] > best[:, 1:]
        best[:, 1:] = np.maximum(best[:, 1:], best[:, :-1])
        best += padded[starts + lag]
        scores[lag] = best[:, -1]
        ending = last == lag
        tail[ending] = best[ending, :-1].max(axis=1)
    return scores, moved, tail, last


def _best_chain(
    fit: np.ndarray, starts: np.ndarray, reach: int, frame_rate: int, cfg: DecoderConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(chosen, follows, moved)``: indices into *starts*, and whether each completes a cycle from the one before."""
    n = len(starts)
    scores, moved, tail, last = _cycle_scores(fit, starts, reach)
    idle = np.cumsum(fit[:, 3], dtype=np.float64)  # stretches without beats read as diastole
    after = tail - idle[starts + last]
    # The S1 frames before the first beat of a chain
    lead = np.concatenate([np.zeros(15), fit[:, 0] - fit[:, 3]])[starts[:, None] + 14 - np.arange(15)]
    before = np.maximum(0.0, np.cumsum(lead, axis=1).max(axis=1)) + fit[starts, 0] - fit[starts, 3]

    lookback = np.arange(1, cfg.max_lookback + 1)
    previous = np.maximum(np.arange(n)[:, None] - lookback, 0)
    lag = starts[:, None] - starts[previous]
    allowed = (np.arange(n)[:, None] >= lookback) & (lag >= cfg.min_rr_sec * frame_rate) & (lag <= reach)
    cycle = np.where(allowed, scores[np.minimum(lag, reach), previous], -np.inf)
    log_rr = np.log(np.maximum(lag, 1))
    out_of_reach = starts.searchsorted(starts - reach)

    # best[i, k]: a chain ending at start i whose previous beat is k starts back (k=0: the chain begins at i)
    best = np.full((n, cfg.max_lookback + 1), -np.inf)
    parent = np.zeros_like(best, dtype=np.int64)
    ended = [(0.0, -1, 0)]  # best finished chain among the first i starts: (score, start, k)
    for i in range(n):
        best[i, 0] = ended[out_of_reach[i]][0] + idle[starts[i]] + before[i]
        options = best[previous[i]]
        change = np.abs(log_rr[i, :, None] - log_rr[previous[i]])
        options[:, 1:] -= cfg.tempo_weight * np.minimum(change, cfg.tempo_max_change)
        parent[i, 1:] = options.argmax(axis=1)
        best[i, 1:] = options.max(axis=1) + cycle[i]
        k = int(best[i].argmax())
        total = float(best[i, k] + after[i])
        ended.append((total, i, k) if total > ended[-1][0] else ended[-1])

    chosen, follows = [], []
    _, i, k = ended[-1]
    while i >= 0:
        chosen.append(i)
        follows.append(k > 0)
        if k:
            i, k = i - k, int(parent[i, k])
        else:
            _, i, k = ended[out_of_reach[i]]
    return np.asarray(chosen[::-1], dtype=np.int64), np.asarray(follows[::-1], dtype=bool), moved


def decode_cycles(
    log_probs: np.ndarray, frame_rate: int = 100, cfg: DecoderConfig = DecoderConfig(),
) -> np.ndarray:
    """``(n_beats, 4)`` frames at which each beat's S1 starts and ends, then its S2.

    The S2 columns are NaN when the beat does not start a complete cycle.
    """
    log_probs = np.maximum(np.asarray(log_probs, dtype=np.float32), _MIN_LOG_PROB)
    starts = _possible_s1(log_probs, cfg) if len(log_probs) else np.empty(0, dtype=np.int64)
    if len(starts) == 0:
        return np.empty((0, 4))
    fit = log_probs - log_probs.max(axis=1, keepdims=True)
    reach = int(round(cfg.max_rr_sec * frame_rate))
    chosen, follows, moved = _best_chain(fit, starts, reach, frame_rate, cfg)
    if len(chosen) == 0:
        return np.empty((0, 4))

    # Retrace each chosen cycle to find the frame at which every state begins
    beats = starts[chosen]
    ends_cycle = np.flatnonzero(follows)
    origin, length = chosen[ends_cycle - 1], beats[ends_cycle] - beats[ends_cycle - 1]
    step = np.full(len(ends_cycle), len(_CHAIN) - 1)
    begins = np.zeros((len(ends_cycle), len(_CHAIN)), dtype=np.int64)
    for lag in range(int(length.max(initial=0)), 0, -1):
        back = (lag <= length) & moved[lag, origin, step]
        begins[back, step[back]] = beats[ends_cycle - 1][back] + lag
        step = step - back

    is_s1 = log_probs.argmax(axis=1) == 0
    s1_start, s1_end = beats.copy(), beats + 1
    s1_start[ends_cycle] = begins[:, 4]
    s1_end[ends_cycle - 1] = begins[:, 1]
    for i in np.flatnonzero(~follows):
        while s1_start[i] > 0 and is_s1[s1_start[i] - 1]:
            s1_start[i] -= 1
    for i in np.flatnonzero(~np.append(follows[1:], False)):
        while s1_end[i] < len(is_s1) and is_s1[s1_end[i]]:
            s1_end[i] += 1
    s2 = np.full((len(beats), 2), np.nan)
    s2[ends_cycle - 1] = begins[:, 2:4]
    return np.column_stack([s1_start, s1_end, s2])
