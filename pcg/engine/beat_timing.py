"""Time each S1 finely enough for beat-to-beat variability.

The states come from 10 ms frames, which is coarse next to a resting RMSSD of a few tens of milliseconds. Each
S1 is therefore moved to where its sound best matches the median sound of the beats around it. The recipe was
chosen against simultaneous ECG on the benchmark's development people.

Noise on top of a sound shifts its best match. How far is estimated from what is left of the sound once the
median is taken away, because a few badly shifted beats are enough to multiply RMSSD.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, resample_poly, sosfiltfilt

from .math_utils import piece_slices

_BAND_HZ = (20.0, 150.0)
_RATE_HZ = 2000  # about; plenty for the band, and matching costs the square of the rate
_HALF_SEC = 0.06  # of the sound that is matched
_SEARCH_SEC = 0.02  # the furthest a beat moves
_TEMPLATE_BEATS = 31
_MIN_MATCH = 0.7  # normalised correlation; a sound less like its neighbours stays where it was
_PASSES = 2  # the second one builds its template from the aligned beats
_THREADS = 4
_BEAT_BLOCK = 128  # beats matched at a time
_DECIMATE_BLOCK = 1 << 17  # output samples
_DECIMATE_MARGIN = 16


def _decimate(samples: np.ndarray, step: int) -> np.ndarray:
    """``resample_poly(samples, 1, step)``, in blocks on a few threads. Every value is the same."""
    n_out = -(-len(samples) // step)

    def block(first: int) -> np.ndarray:
        # Its filter reaches 10 output samples to either side.
        lo, last = max(0, first - _DECIMATE_MARGIN), min(n_out, first + _DECIMATE_BLOCK)
        part = resample_poly(samples[lo * step : (last + _DECIMATE_MARGIN) * step], 1, step)
        return part[first - lo : last - lo]

    starts = range(0, n_out, _DECIMATE_BLOCK)
    if len(starts) < 2:
        return resample_poly(samples, 1, step)
    with ThreadPoolExecutor(_THREADS) as pool:
        return np.concatenate(list(pool.map(block, starts)))


def _timing_errors(sounds: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Expected error, in samples, of matching each sound to its template: its noise, as the match responds to it."""
    def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", a, b)

    length = sounds.shape[1]
    slopes = np.gradient(templates, axis=1)
    gains = dot(sounds, templates) / np.maximum(dot(templates, templates), 1e-20)
    noise = sounds - gains[:, None] * templates
    # The noise counts as much as it resembles the template's slope, averaged over where it could have fallen.
    size = next_fast_len(2 * length - 1, real=True)
    response = irfft(rfft(noise, size, axis=1) * rfft(slopes, size, axis=1), size, axis=1)[:, : 2 * length - 1]
    return np.sqrt(dot(response, response) / length) / (np.maximum(dot(slopes, slopes), 1e-20) * np.maximum(gains, 0.2))


def _match(around: np.ndarray, aligned: np.ndarray, first: int, last: int, search: int) -> Tuple[np.ndarray, np.ndarray]:
    """The shift of beats *first* to *last*, and its expected error, both in samples."""
    size = min(_TEMPLATE_BEATS, len(aligned))
    beats = np.arange(first, last)
    group = np.clip(beats - _TEMPLATE_BEATS // 2, 0, len(aligned) - size)  # the first beat of each one's template
    groups = sliding_window_view(aligned, size, axis=0)[group[0] : group[-1] + 1]
    templates = np.median(groups, axis=-1)[group - group[0]]
    sounds = sliding_window_view(around[first:last], aligned.shape[1], axis=1)  # beat, shift, sample
    match = np.einsum("ijk,ik->ij", sounds, templates)
    norm = np.sqrt(np.einsum("ijk,ijk->ij", sounds, sounds)) * np.linalg.norm(templates, axis=1)[:, None]
    match = match / np.maximum(norm, 1e-12)

    shift, error = np.zeros(len(beats)), np.full(len(beats), np.inf)
    best = np.argmax(match, axis=1)
    # A best match at the edge of the search is not a peak.
    k = np.flatnonzero((match[np.arange(len(beats)), best] >= _MIN_MATCH) & (best > 0) & (best < match.shape[1] - 1))
    if len(k):
        j = best[k]
        before, at, after = match[k, j - 1], match[k, j], match[k, j + 1]
        curve = before - 2.0 * at + after
        flat = curve == 0
        shift[k] = j - search + np.where(flat, 0.0, 0.5 * (before - after) / np.where(flat, 1.0, curve))
        error[k] = _timing_errors(sounds[k, j], templates[k])
    return shift, error


def refine_beat_times(
    samples: np.ndarray, sample_rate: int, times: np.ndarray, cuts: Sequence[float] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """*times* (seconds) of the S1 sounds, each moved by at most ``_SEARCH_SEC``, and their expected errors (seconds).

    The error is infinite for a beat that could not be matched. Beats are compared only with those between the
    same *cuts* (seconds).
    """
    times = np.asarray(times, dtype=np.float64)
    if len(cuts):
        edges = np.r_[0.0, np.sort(cuts), np.inf]
        out, errors = times.copy(), np.full(len(times), np.inf)
        for part in piece_slices(times, cuts):
            piece = np.searchsorted(edges, times[part.start], side="right")
            first = int(round(edges[piece - 1] * sample_rate))
            last = int(round(min(edges[piece] * sample_rate, len(samples))))
            begin = first / sample_rate
            fine, errors[part] = refine_beat_times(samples[first:last], sample_rate, times[part] - begin)
            out[part] = fine + begin
        return out, errors
    if len(times) < 3 or sample_rate <= 2 * _BAND_HZ[1] or len(samples) < sample_rate:
        return times.copy(), np.full(len(times), np.inf)
    step = max(1, int(sample_rate // _RATE_HZ))
    if step > 1:
        samples = _decimate(samples, step)
    rate = sample_rate / step
    sos = butter(4, _BAND_HZ, btype="band", fs=rate, output="sos")
    half, search = int(round(_HALF_SEC * rate)), int(round(_SEARCH_SEC * rate))
    pad = half + 2 * search + 2
    x = np.pad(sosfiltfilt(sos, np.asarray(samples, dtype=np.float64)), pad)
    at = np.clip(np.rint(times * rate).astype(np.int64), 0, len(samples) - 1) + pad
    around = x[at[:, None] + np.arange(-half - search, half + search + 1)]

    shift = np.zeros(len(times))  # in samples
    with ThreadPoolExecutor(_THREADS) as pool:
        for _ in range(_PASSES):
            aligned = x[(at + np.rint(shift).astype(np.int64))[:, None] + np.arange(-half, half + 1)]
            parts = pool.map(
                lambda first: _match(around, aligned, first, min(first + _BEAT_BLOCK, len(times)), search),
                range(0, len(times), _BEAT_BLOCK))
            shift, error = (np.concatenate(column) for column in zip(*parts))
    return times + shift / rate, error / rate
