"""Time each S1 finely enough for beat-to-beat variability.

The states come from 10 ms frames, which is coarse next to a resting RMSSD of a few tens of milliseconds. Each
S1 is therefore moved to where its sound best matches the median sound of the beats around it. The recipe was
chosen against simultaneous ECG on the benchmark's development people.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

_BAND_HZ = (20.0, 150.0)
_HALF_SEC = 0.06  # of the sound that is matched
_SEARCH_SEC = 0.02  # the furthest a beat moves
_TEMPLATE_BEATS = 31
_MIN_MATCH = 0.7  # normalised correlation; a sound less like its neighbours stays where it was
_PASSES = 2  # the second one builds its template from the aligned beats


def refine_beat_times(samples: np.ndarray, sample_rate: int, times: np.ndarray) -> np.ndarray:
    """*times* (seconds) of the S1 sounds, each moved by at most ``_SEARCH_SEC``."""
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 3 or sample_rate <= 2 * _BAND_HZ[1] or len(samples) < sample_rate:
        return times.copy()
    sos = butter(4, _BAND_HZ, btype="band", fs=sample_rate, output="sos")
    half, search = int(round(_HALF_SEC * sample_rate)), int(round(_SEARCH_SEC * sample_rate))
    pad = half + 2 * search + 2
    x = np.pad(sosfiltfilt(sos, np.asarray(samples, dtype=np.float64)), pad)
    at = np.clip(np.rint(times * sample_rate).astype(np.int64), 0, len(samples) - 1) + pad
    around = x[at[:, None] + np.arange(-half - search, half + search + 1)]

    shift = np.zeros(len(times))  # in samples
    for _ in range(_PASSES):
        aligned = x[(at + np.rint(shift).astype(np.int64))[:, None] + np.arange(-half, half + 1)]
        shift = np.zeros(len(times))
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
    return times + shift / sample_rate
