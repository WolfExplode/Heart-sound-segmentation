"""Split a recording into three stems: S1, S2 and everything else.

The labels say where each sound is. How it sounds is learned from the beats around it: the median spectrogram of
neighbouring S1s (or S2s), in which noise that does not repeat with the beat cancels out. Each time and frequency
of the recording is then shared between the heart sound and the rest. The stems add up to the recording.

A stem is an estimate for listening. What overlaps a heart sound in both time and frequency cannot be told apart
fully, and a sound that is not labelled stays in the rest.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np
from scipy.signal import istft, stft
import soundfile as sf

from pcg import audio
from pcg.annotation import S1, S2, SOUNDS, Span
from pcg.engine.beat_timing import refine_beat_times
from pcg.engine.signal import _resample

REST = "rest"
STEMS = (S1, S2, REST)

_RATE_HZ = 4000  # heart sounds lie far below its Nyquist frequency; anything above goes to the rest
_WINDOW = 256  # 64 ms
_HOP = 32  # 8 ms
_FRAME_SEC = _HOP / _RATE_HZ
_LOW_HZ = 20.0  # rumble below this is not heart sound
_MARGIN_SEC = 0.03  # how far a sound reaches beyond its label
_FADE_SEC = 0.02
_BACKGROUND_SEC = 0.12  # of each neighbouring gap, for the background under a sound
_TEMPLATE_BEATS = 31
_PASSES = 2
_MAX_THREADS = 4
_EPS = 1e-20


@dataclass(frozen=True)
class MaskConfig:
    headroom: float = 4.0  # how much louder than its neighbours' median a sound may be, in power
    trust_template: float = 0.5  # 0: take the power found in the beat itself, 1: take the neighbours' median


def _background(power: np.ndarray, sounds: np.ndarray) -> np.ndarray:
    """Power of what lies under the sounds, interpolated between the gaps on either side. *power* is (frames, bins)."""
    out = power.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, sounds, False]))
    near = max(1, int(round(_BACKGROUND_SEC / _FRAME_SEC)))
    starts, ends = edges[::2], edges[1::2]
    gap_before = np.r_[0, ends[:-1]]
    gap_after = np.r_[starts[1:], len(power)]
    for a, b, lo, hi in zip(starts, ends, gap_before, gap_after):
        before, after = power[max(lo, a - near) : a], power[b : min(hi, b + near)]
        if not len(before) and not len(after):
            out[a:b] = 0.0
            continue
        left = np.log(before.mean(axis=0) + _EPS) if len(before) else None
        right = np.log(after.mean(axis=0) + _EPS) if len(after) else left
        left = right if left is None else left
        w = ((np.arange(a, b) - a + 1) / (b - a + 1))[:, None]
        out[a:b] = np.exp((1 - w) * left + w * right)
    return out


def _templates(excess: np.ndarray) -> np.ndarray:
    """Expected power of each sound, from the median of those around it. *excess* is (sounds, frames, bins)."""
    n = len(excess)
    flat = excess.reshape(n, -1)
    gain = flat.sum(axis=1) + _EPS
    out = np.empty_like(flat)
    for _ in range(_PASSES):
        scaled = flat / gain[:, None]

        def around(k: int) -> None:
            first = max(0, min(k - _TEMPLATE_BEATS // 2, n - _TEMPLATE_BEATS))
            out[k] = np.median(scaled[first : first + _TEMPLATE_BEATS], axis=0)

        with ThreadPoolExecutor(max_workers=max(1, min(_MAX_THREADS, os.cpu_count() or 1))) as pool:
            list(pool.map(around, range(n)))  # NumPy releases the GIL while it sorts
        # The loudness of this beat, from the median over the sound's own strongest bins: a knock covers few of them.
        for k in range(n):
            strong = out[k] >= 0.1 * out[k].max()
            if out[k].max() > 0:
                gain[k] = np.median(flat[k][strong] / out[k][strong]) + _EPS
    return (out * gain[:, None]).reshape(excess.shape)


def _masks(power: np.ndarray, times: Dict[str, np.ndarray], half: Dict[str, float], cfg: MaskConfig):
    n_frames, n_bins = power.shape
    clock = np.arange(n_frames) * _FRAME_SEC
    weight = {k: np.zeros(n_frames) for k in SOUNDS}
    for kind in SOUNDS:
        for t in times[kind]:
            a, b = np.searchsorted(clock, [t - half[kind] - _FADE_SEC, t + half[kind] + _FADE_SEC])
            fade = np.clip((half[kind] + _FADE_SEC - np.abs(clock[a:b] - t)) / _FADE_SEC, 0, 1)
            weight[kind][a:b] = np.maximum(weight[kind][a:b], fade)
    background = _background(power, (weight[S1] > 0) | (weight[S2] > 0))
    excess = np.maximum(power - background, 0.0)
    heart = {}
    for kind in SOUNDS:
        expected = np.zeros((n_frames, n_bins), dtype=np.float32)
        if len(times[kind]):
            reach = int(np.ceil((half[kind] + _FADE_SEC) / _FRAME_SEC))
            at = np.rint(times[kind] / _FRAME_SEC).astype(int)[:, None] + np.arange(-reach, reach + 1)
            inside = (at >= 0) & (at < n_frames)
            at = np.clip(at, 0, n_frames - 1)
            patches = excess[at] * inside[:, :, None]
            for index, ok, patch in zip(at, inside, _templates(patches)):
                expected[index[ok]] = np.maximum(expected[index[ok]], patch[ok])
        found = np.minimum(excess, cfg.headroom * expected)
        heart[kind] = expected**cfg.trust_template * found ** (1 - cfg.trust_template) * weight[kind][:, None]
    # What the heart sounds do not explain, and never less than the background.
    both = heart[S1] + heart[S2]
    other = np.maximum(background, power - cfg.headroom * both)
    low = np.arange(n_bins) * _RATE_HZ / _WINDOW < _LOW_HZ
    total = both + other + _EPS
    out = {}
    for kind in SOUNDS:
        out[kind] = heart[kind] / total
        out[kind][:, low] = 0.0
    return out


def template_masks(low: np.ndarray, spans: Sequence[Span], cfg: MaskConfig = MaskConfig()):
    """``(spectrum, {S1: mask, S2: mask})``, both (frames, bins), of audio at ``_RATE_HZ``."""
    times, half = {}, {}
    for kind in SOUNDS:
        mine = [s for s in spans if s.kind == kind]
        centers = np.array([s.center for s in mine])
        times[kind] = np.sort(refine_beat_times(low, _RATE_HZ, centers)[0]) if len(mine) else centers
        half[kind] = float(np.median([s.end - s.start for s in mine])) / 2 + _MARGIN_SEC if mine else 0.0
    z = stft(low, _RATE_HZ, nperseg=_WINDOW, noverlap=_WINDOW - _HOP)[2].T.astype(np.complex64)
    return z, _masks(np.abs(z) ** 2, times, half, cfg)


def _separate_piece(x: np.ndarray, sample_rate: int, spans: Sequence[Span], cfg: MaskConfig) -> Dict[str, np.ndarray]:
    out = {k: np.zeros(len(x), dtype=np.float32) for k in SOUNDS}
    if not spans or len(x) < sample_rate * _WINDOW / _RATE_HZ:
        return out
    low = _resample(x.astype(np.float64), sample_rate, _RATE_HZ)
    z, masks = template_masks(low, spans, cfg)
    for kind in SOUNDS:
        _, y = istft((z * masks[kind]).T, _RATE_HZ, nperseg=_WINDOW, noverlap=_WINDOW - _HOP)
        y = _resample(np.pad(y, (0, max(0, len(low) - len(y))))[: len(low)], _RATE_HZ, sample_rate)
        out[kind] = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].astype(np.float32)
    return out


def separate(
    samples: np.ndarray, sample_rate: int, spans: Sequence[Span], cuts: Sequence[float] = (),
    cfg: MaskConfig = MaskConfig(),
) -> Dict[str, np.ndarray]:
    """The S1, S2 and rest stems of mono *samples*, each as long as the input. They add up to it.

    *spans* are labelled sounds, in seconds. Sounds are compared only with those between the same *cuts*.
    """
    samples = np.asarray(samples, dtype=np.float32)
    edges = [0, *(int(round(t * sample_rate)) for t in sorted(cuts)), len(samples)]
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        t0, t1 = a / sample_rate, b / sample_rate
        mine = [Span(s.kind, s.start - t0, s.end - t0) for s in spans if s.kind in SOUNDS and t0 <= s.center < t1]
        parts.append(_separate_piece(samples[a:b], sample_rate, mine, cfg))
    out = {k: np.concatenate([p[k] for p in parts]) if parts else samples.copy() for k in SOUNDS}
    out[REST] = samples - out[S1] - out[S2]
    return out


def write_wavs(
    recording: os.PathLike | str, channel: str, spans: Sequence[Span], cuts: Sequence[float],
    files: Mapping[Path, Sequence[str]], start: float = 0.0, end: float = float("inf"),
) -> None:
    """Write each of *files*, a path and the stems mixed into it, from *start* to *end* seconds.

    The whole recording is split whatever the range, so that every sound is compared with the same beats. All files
    keep the recording's loudness and full sample rate, as 32-bit float, which cannot clip.
    """
    if any(Path(p).resolve() == Path(recording).resolve() for p in files):
        raise ValueError("The recording itself cannot be replaced. Choose another file name.")
    if not any(s.kind in SOUNDS for s in spans):
        raise ValueError("There are no S1 or S2 labels to split by.")
    signal = audio.engine_signals(recording, channel)[0][1]
    rate = signal.sample_rate
    length = len(signal.samples)
    first, last = (int(round(min(max(t, 0.0) * rate, length))) for t in (start, end))
    if last <= first:
        raise ValueError("The chosen range has no audio.")
    out = separate(signal.samples, rate, spans, cuts)
    for path, names in files.items():
        part = Path(path).with_name(Path(path).name + ".part")
        try:
            sf.write(str(part), sum(out[n][first:last] for n in names), rate, subtype="FLOAT", format="WAV")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
