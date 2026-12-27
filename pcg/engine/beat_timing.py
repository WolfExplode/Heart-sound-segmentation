"""Time each S1 finely enough for beat-to-beat variability.

The states come from 10 ms frames, which is coarse next to a resting RMSSD of a few tens of milliseconds. Each
S1 is therefore moved to where its sound best matches the median sound of the beats around it. The recipe was
chosen against simultaneous ECG on the benchmark's development people.

Noise on top of a sound shifts its best match. How far is estimated from what is left of the sound once the
median is taken away, because a few badly shifted beats are enough to multiply RMSSD.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

from .math_utils import piece_slices

_BAND_HZ = (20.0, 150.0)
_RATE_HZ = 2000  # about; plenty for the band, and matching costs the square of the rate
_HALF_SEC = 0.06  # of the sound that is matched
_SEARCH_SEC = 0.02  # the furthest a beat moves
_TEMPLATE_BEATS = 31
_MIN_MATCH = 0.7  # normalised correlation; a sound less like its neighbours stays where it was
_PASSES = 2  # the second one builds its template from the aligned beats


def _timing_error(sound: np.ndarray, template: np.ndarray) -> float:
    """Expected error, in samples, of matching *sound* to *template*: its noise, as the match responds to it."""
    slope = np.gradient(template)
    gain = np.dot(sound, template) / max(np.dot(template, template), 1e-20)
    noise = sound - gain * template
    # The noise counts as much as it resembles the template's slope, averaged over where it could have fallen.
    response = np.sqrt(np.sum(fftconvolve(noise, slope) ** 2) / len(sound))
    return float(response / (max(np.dot(slope, slope), 1e-20) * max(gain, 0.2)))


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
        samples = resample_poly(samples, 1, step)
    rate = sample_rate / step
    sos = butter(4, _BAND_HZ, btype="band", fs=rate, output="sos")
    half, search = int(round(_HALF_SEC * rate)), int(round(_SEARCH_SEC * rate))
    pad = half + 2 * search + 2
    x = np.pad(sosfiltfilt(sos, np.asarray(samples, dtype=np.float64)), pad)
    at = np.clip(np.rint(times * rate).astype(np.int64), 0, len(samples) - 1) + pad
    around = x[at[:, None] + np.arange(-half - search, half + search + 1)]

    shift = np.zeros(len(times))  # in samples
    for _ in range(_PASSES):
        aligned = x[(at + np.rint(shift).astype(np.int64))[:, None] + np.arange(-half, half + 1)]
        shift, error = np.zeros(len(times)), np.full(len(times), np.inf)
        for k in range(len(times)):
            first = max(0, min(k - _TEMPLATE_BEATS // 2, len(times) - _TEMPLATE_BEATS))
            template = np.median(aligned[first : first + _TEMPLATE_BEATS], axis=0)
            match = np.correlate(around[k], template, "valid")
            norm = np.sqrt(np.convolve(around[k] ** 2, np.ones(len(template)), "valid")) * np.linalg.norm(template)
            match = match / np.maximum(norm, 1e-12)
            j = int(np.argmax(match))
            # A best match at the edge of the search is not a peak.
            if match[j] >= _MIN_MATCH and 0 < j < len(match) - 1:
                curve = match[j - 1] - 2.0 * match[j] + match[j + 1]
                between = 0.5 * (match[j - 1] - match[j + 1]) / curve if curve else 0.0
                shift[k] = j - search + between
                error[k] = _timing_error(around[k, j : j + len(template)], template)
    return times + shift / rate, error / rate
