"""Split a recording into three stems: S1, S2 and everything else.

The labels say where each sound is. How it sounds, and how far it rings on, is learned from the beats around it: the
median spectrogram of neighbouring S1s (or S2s), in which noise that does not repeat with the beat cancels out. Each
time and pitch of the recording is then shared between the heart sound and the rest.

Taking a sound out leaves a hole in the background, and holes in time with the heart are a rhythm of their own. The
rest is therefore filled up, under each sound, with noise of the level and colour found on either side of it.

A stem is an estimate for listening. What the rest holds under a heart sound is mostly that filling, and a sound that
is not labelled stays in the rest.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.fft import irfft, rfft
import soundfile as sf

from pcg import audio
from pcg.annotation import S1, S2, SOUNDS, Span
from pcg.engine.beat_timing import refine_beat_times

REST = "rest"
STEMS = (S1, S2, REST)

_HOP_SEC = 0.008
_OVERLAP = 8  # hops in a window, which is thus 64 ms
_FINE_HZ = 1000.0  # below this every frequency bin counts by itself, above it they are pooled in bands
_BAND_RATIO = 1.12
_BEFORE_SEC, _AFTER_SEC = 0.09, 0.17  # the furthest a sound can reach from its middle
_REACH_DB = 1.5  # a sound ends where it is less than this above the background
_QUIET_FRAMES = 3  # always left between two sounds, to hear the background in
_FADE_FRAMES = 2
_BACKGROUND_FRAMES = 15  # of each neighbouring gap, for the background under a sound
_TEMPLATE_BEATS = 31
_PASSES = 2
_MAX_THREADS = 4
_BLOCK_FRAMES = 2048
_EPS = 1e-20


@dataclass(frozen=True)
class MaskConfig:
    headroom: float = 6.0  # how much louder than its neighbours' median a sound may be, in power
    trust_template: float = 0.5  # 0: take the power found in the beat itself, 1: take the neighbours' median
    strength: float = 1.0  # above 1 more goes to the heart sounds than is likely theirs


@dataclass(frozen=True)
class Split:
    """The S1 and S2 stems, and for each the filling of the hole it leaves."""

    sounds: Dict[str, np.ndarray]
    filling: Dict[str, np.ndarray]

    def rest(self, samples: np.ndarray) -> np.ndarray:
        return mix(samples, self.sounds, self.filling, {S1: 0.0, S2: 0.0, REST: 1.0})


def mix(samples: np.ndarray, sounds: Mapping[str, np.ndarray], filling: Mapping[str, np.ndarray], gain: Mapping):
    """The stems at the volumes in *gain*. A hole is filled only as far as its heart sound is turned down, so at equal
    volumes this is the recording."""
    out = samples * gain[REST]
    for k in SOUNDS:
        out = out + sounds[k] * (gain[k] - gain[REST]) + filling[k] * np.maximum(gain[REST] - gain[k], 0.0)
    return out


class _Bands:
    """Frequency bins pooled into bands, fine at the bottom and wider towards the top."""

    def __init__(self, sample_rate: int, window: int):
        hz = sample_rate / window
        edges = list(range(min(int(_FINE_HZ / hz), window // 2 + 1) + 1))
        while edges[-1] < window // 2 + 1:
            edges.append(min(window // 2 + 1, max(edges[-1] + 1, int(round(edges[-1] * _BAND_RATIO)))))
        self.edges = np.array(edges)
        self.width = np.diff(self.edges).astype(np.float32)
        center = (self.edges[:-1] + self.edges[1:] - 1) / 2
        at = np.interp(np.arange(window // 2 + 1), center, np.arange(len(center)))
        self.low = np.minimum(at.astype(int), len(center) - 1)
        self.high = np.minimum(self.low + 1, len(center) - 1)
        self.part = (at - self.low).astype(np.float32)

    def pool(self, power: np.ndarray) -> np.ndarray:
        return np.add.reduceat(power, self.edges[:-1], axis=1) / self.width

    def spread(self, bands: np.ndarray) -> np.ndarray:
        return bands[:, self.low] * (1 - self.part) + bands[:, self.high] * self.part


class _Frames:
    """Overlapping windows of a signal, read and written in blocks so that long recordings fit in memory."""

    def __init__(self, length: int, sample_rate: int):
        self.hop = max(1, int(round(_HOP_SEC * sample_rate)))
        self.window = self.hop * _OVERLAP
        self.length = length
        self.count = length // self.hop + 2
        self.shape = np.hanning(self.window + 1)[:-1].astype(np.float32)
        self.sec = self.hop / sample_rate

    def blocks(self) -> List[Tuple[int, int]]:
        return [(a, min(a + _BLOCK_FRAMES, self.count)) for a in range(0, self.count, _BLOCK_FRAMES)]

    def spectrum(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        first = a * self.hop - self.window // 2
        last = (b - 1) * self.hop + self.window // 2
        part = np.pad(x[max(first, 0) : max(last, 0)], (max(-first, 0), max(last - max(len(x), first, 0), 0)))
        frames = np.lib.stride_tricks.sliding_window_view(part, self.window)[:: self.hop][: b - a]
        return rfft(frames * self.shape, axis=1)

    def add(self, out: np.ndarray, spectrum: np.ndarray, a: int) -> None:
        frames = irfft(spectrum, self.window, axis=1) * (self.shape / (_OVERLAP * 3 / 8))
        buffer = np.zeros((len(frames) + _OVERLAP - 1) * self.hop, dtype=np.float32)
        for k in range(_OVERLAP):
            part = frames[:, k * self.hop : (k + 1) * self.hop]
            buffer[k * self.hop : (k + len(frames)) * self.hop] += part.reshape(-1)
        first = a * self.hop - self.window // 2
        lo, hi = max(first, 0), min(first + len(buffer), self.length)
        if hi > lo:
            out[lo:hi] += buffer[lo - first : hi - first]


def _threads(run, items) -> list:
    with ThreadPoolExecutor(max_workers=max(1, min(_MAX_THREADS, os.cpu_count() or 1))) as pool:
        return list(pool.map(run, items))  # NumPy and SciPy release the GIL for the heavy work


def _reach(level: np.ndarray, at: np.ndarray, quiet: np.ndarray, back: int, ahead: int) -> Tuple[int, int]:
    """Frames before and after its middle that a sound typically rises above the background. *level* is in dB."""
    offsets = np.arange(-back, ahead + 1)
    index = np.clip(at[:, None] + offsets, 0, len(level) - 1)
    above = np.median(level[index] - quiet[at][:, None], axis=0)
    # The pitches at which this sound stands out most, a quarter of them, decide how long it lasts.
    strongest = np.argsort(above[back - 2 : back + 3].mean(axis=0))[-max(1, above.shape[1] // 4) :]
    loud = above[:, strongest].mean(axis=1) > _REACH_DB
    a = b = back
    while a > 0 and loud[a - 1]:
        a -= 1
    while b < len(loud) - 1 and loud[b + 1]:
        b += 1
    return back - a, b - back


def _extents(power: np.ndarray, times: Dict[str, np.ndarray], half: Dict[str, float], sec: float):
    """First and last frame of every sound, in order of time, with its kind."""
    level = 10 * np.log10(power + _EPS)
    order = sorted((t, k) for k in SOUNDS for t in times[k])
    at = {k: np.clip(np.rint(times[k] / sec).astype(int), 0, len(power) - 1) for k in SOUNDS}
    # Background to measure against: the quiet end of every second, per band.
    span = max(1, int(round(1.0 / sec)))
    starts = np.arange(0, len(power), span)
    quiet = np.stack([np.quantile(level[max(0, a - span // 2) : a + span + span // 2], 0.25, axis=0) for a in starts])
    quiet = quiet[np.minimum(np.arange(len(power)) // span, len(starts) - 1)] + 2.0  # its middle, from its lower quarter
    back, ahead = int(_BEFORE_SEC / sec), int(_AFTER_SEC / sec)
    reach = {}
    for k in SOUNDS:
        if len(at[k]):
            least = int(np.ceil(half[k] / sec))
            a, b = _reach(level, at[k], quiet, back, ahead)
            reach[k] = max(a, least), max(b, least)
    rows = [[int(round(t / sec)) - reach[k][0], int(round(t / sec)) + reach[k][1], k, t] for t, k in order]
    for one, two in zip(rows, rows[1:]):
        over = one[1] + _QUIET_FRAMES + 1 - two[0]
        if over > 0:  # share the loss, but keep each sound's own middle
            cut = min(over - over // 2, max(0, one[1] - int(round(one[3] / sec)) - 1))
            one[1] -= cut
            two[0] = min(two[0] + over - cut, int(round(two[3] / sec)) - 1)
    return rows, reach


def _level(power: np.ndarray) -> np.ndarray:
    """Log of the typical power of noise per band: from the mean amplitude, which a passing click raises less."""
    return 2 * np.log(np.sqrt(power).mean(axis=0) + _EPS) + np.log(4 / np.pi)


def _background(power: np.ndarray, sounds: np.ndarray) -> np.ndarray:
    """Power of what lies under the sounds, interpolated between the gaps on either side. *power* is (frames, bands)."""
    out = power.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, sounds, False]))
    starts, ends = edges[::2], edges[1::2]
    gap_before = np.r_[0, ends[:-1]]
    gap_after = np.r_[starts[1:], len(power)]
    for a, b, lo, hi in zip(starts, ends, gap_before, gap_after):
        before, after = power[max(lo, a - _BACKGROUND_FRAMES) : a], power[b : min(hi, b + _BACKGROUND_FRAMES)]
        if not len(before) and not len(after):
            out[a:b] = 0.0
            continue
        left = _level(before) if len(before) else None
        right = _level(after) if len(after) else left
        left = right if left is None else left
        w = ((np.arange(a, b) - a + 1) / (b - a + 1))[:, None]
        out[a:b] = np.exp((1 - w) * left + w * right)
    return out


def _templates(excess: np.ndarray) -> np.ndarray:
    """Expected power of each sound, from the median of those around it. *excess* is (sounds, frames, bands)."""
    n = len(excess)
    flat = excess.reshape(n, -1)
    gain = flat.sum(axis=1) + _EPS
    out = np.empty_like(flat)
    for _ in range(_PASSES):
        scaled = flat / gain[:, None]

        def around(k: int) -> None:
            first = max(0, min(k - _TEMPLATE_BEATS // 2, n - _TEMPLATE_BEATS))
            out[k] = np.median(scaled[first : first + _TEMPLATE_BEATS], axis=0)

        _threads(around, range(n))
        # The loudness of this beat, from the median over the sound's own strongest bins: a knock covers few of them.
        for k in range(n):
            strong = out[k] >= 0.1 * out[k].max()
            if out[k].max() > 0:
                gain[k] = np.median(flat[k][strong] / out[k][strong]) + _EPS
    return (out * gain[:, None]).reshape(excess.shape)


def _masks(power: np.ndarray, rows, reach, sec: float, cfg: MaskConfig):
    """Share of each sound per frame and band, and the power its filling needs."""
    n_frames, n_bands = power.shape
    weight = {k: np.zeros(n_frames, dtype=np.float32) for k in SOUNDS}
    for a, b, k, _ in rows:
        lo, hi = max(0, a - _FADE_FRAMES), min(n_frames, b + _FADE_FRAMES + 1)
        i = np.arange(lo, hi)
        fade = np.clip(np.minimum(i - a, b - i) / (_FADE_FRAMES + 1) + 1, 0, 1)
        weight[k][lo:hi] = np.maximum(weight[k][lo:hi], fade)
    background = _background(power, (weight[S1] >= 1) | (weight[S2] >= 1))
    excess = np.maximum(power - background, 0.0)
    heart = {}
    for k in SOUNDS:
        expected = np.zeros((n_frames, n_bands), dtype=np.float32)
        mine = np.array([int(round(t / sec)) for _, _, kind, t in rows if kind == k])
        if len(mine):
            at = mine[:, None] + np.arange(-reach[k][0] - _FADE_FRAMES, reach[k][1] + _FADE_FRAMES + 1)
            inside = (at >= 0) & (at < n_frames)
            at = np.clip(at, 0, n_frames - 1)
            for index, ok, patch in zip(at, inside, _templates(excess[at] * inside[:, :, None])):
                expected[index[ok]] = np.maximum(expected[index[ok]], patch[ok])
        found = np.minimum(excess, cfg.headroom * expected)
        heart[k] = expected**cfg.trust_template * found ** (1 - cfg.trust_template) * weight[k][:, None]
    # What the heart sounds do not explain, and never less than the background.
    both = heart[S1] + heart[S2]
    other = np.maximum(background, power - cfg.headroom * both)
    total = cfg.strength * both + other + _EPS
    masks = {k: (cfg.strength * heart[k] / total).astype(np.float32) for k in SOUNDS}
    left = (1 - masks[S1] - masks[S2]) ** 2 * power
    missing = np.maximum(background - left, 0.0)
    fill = {k: np.sqrt(missing * (heart[k] / (both + _EPS))).astype(np.float32) for k in SOUNDS}
    return masks, fill


def _split_piece(x: np.ndarray, sample_rate: int, spans: Sequence[Span], cfg: MaskConfig) -> Split:
    out = Split(*({k: np.zeros(len(x), dtype=np.float32) for k in SOUNDS} for _ in range(2)))
    frames = _Frames(len(x), sample_rate)
    if not spans or len(x) < frames.window:
        return out
    bands = _Bands(sample_rate, frames.window)
    times, half = {}, {}
    for kind in SOUNDS:
        mine = [s for s in spans if s.kind == kind]
        centers = np.array([s.center for s in mine])
        times[kind] = np.sort(refine_beat_times(x, sample_rate, centers)[0]) if len(mine) else centers
        half[kind] = float(np.median([s.end - s.start for s in mine])) / 2 if mine else 0.0
    blocks = frames.blocks()
    power = np.concatenate(_threads(lambda ab: bands.pool(np.abs(frames.spectrum(x, *ab)) ** 2), blocks))
    masks, fill = _masks(power, *_extents(power, times, half, frames.sec), frames.sec, cfg)
    noise = np.random.default_rng(0).standard_normal(len(x), dtype=np.float32)
    loudness = float(np.sqrt(np.sum(frames.shape**2)))  # of a spectrum of this noise

    def render(ab: Tuple[int, int]):
        a, b = ab
        z = frames.spectrum(x, a, b)
        filler = frames.spectrum(noise, a, b) / loudness
        return a, {k: (z * bands.spread(masks[k][a:b]), filler * bands.spread(fill[k][a:b])) for k in SOUNDS}

    for i in range(0, len(blocks), _MAX_THREADS):  # a few at a time, to bound memory
        for a, parts in _threads(render, blocks[i : i + _MAX_THREADS]):
            for k, (sound, filler) in parts.items():
                frames.add(out.sounds[k], sound, a)
                frames.add(out.filling[k], filler, a)
    return out


def split(
    samples: np.ndarray, sample_rate: int, spans: Sequence[Span], cuts: Sequence[float] = (),
    cfg: MaskConfig = MaskConfig(),
) -> Split:
    """The heart sounds of mono *samples* and the filling for the holes they leave, each as long as the input.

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
        parts.append(_split_piece(samples[a:b], sample_rate, mine, cfg))
    if len(parts) == 1:
        return parts[0]
    return Split(*(
        {k: np.concatenate([getattr(p, name)[k] for p in parts]) if parts else samples.copy() for k in SOUNDS}
        for name in ("sounds", "filling")
    ))


def separate(
    samples: np.ndarray, sample_rate: int, spans: Sequence[Span], cuts: Sequence[float] = (),
    cfg: MaskConfig = MaskConfig(),
) -> Dict[str, np.ndarray]:
    """The S1, S2 and rest stems of mono *samples*. They add up to it but for the filling in the rest."""
    samples = np.asarray(samples, dtype=np.float32)
    found = split(samples, sample_rate, spans, cuts, cfg)
    return {**found.sounds, REST: found.rest(samples).astype(np.float32)}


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
    parts = split(signal.samples, rate, spans, cuts)
    sounds, filling = ({k: y[first:last] for k, y in p.items()} for p in (parts.sounds, parts.filling))
    for path, names in files.items():
        part = Path(path).with_name(Path(path).name + ".part")
        try:
            wanted = mix(signal.samples[first:last], sounds, filling, {n: float(n in names) for n in STEMS})
            sf.write(str(part), wanted.astype(np.float32), rate, subtype="FLOAT", format="WAV")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
