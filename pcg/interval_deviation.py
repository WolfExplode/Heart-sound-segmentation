"""How much longer or shorter each interval of the heartbeat is than expected at the heart rate around it.

RR deviation is about the time from one S1 to the next. What is expected follows from the heart rate itself, as
60000 / BPM: the median of the eight intervals before and the eight after. An interval on one side counts only together
with its mirror image on the other, so a steadily rising or falling heart rate adds nothing.

S1-S2 deviation is about the time from S1 to the S2 of the same beat. What is expected comes from a formula that is the
same for every recording, ``expected_systole_ms``, so recordings can be compared and slow changes show. People and
microphones differ from it by more (typically 15 ms) than one beat does from the next (a few ms), so that variation is
given separately, against the beats around each beat.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from pcg import annotation as an
from pcg.engine import AudioSignal
from pcg.engine.beat_timing import refine_beat_times
from pcg.engine.math_utils import piece_index, piece_slices

NEIGHBOURS = 8  # intervals on each side
MIN_PAIRS = 4   # of them that must be usable, or the expected interval is unknown
MIN_BEATS = 20  # for a typical value
_EXPECTED_NOISE = 1.08  # the expected interval is made of mistimed beats too, which adds this factor (simulated)
_NORMAL_MEDIAN = 0.6745  # median distance from the mean of a normal distribution, in standard deviations
_MAX_SYSTOLE_DEVIATION = 0.25  # of the S1-S2 intervals around it; more means that another sound was taken for S2
_MAX_UNTIMED_SEC = 8.0  # without a timed S1-S2 interval, before the beats on either side are kept apart
_RR_SEC = (0.25, 2.0)  # plausible S1-S1 intervals
_RATE_HZ = 2000  # as in ``beat_timing``
_ALIGN_BAND_HZ = (20.0, 45.0)
_CHECK_BANDS_HZ = ((20.0, 55.0), (65.0, 150.0))
_CHECK_BLOCKS, _CHECK_BLOCK_BEATS = 5, 100  # of a long recording, to save time
_CHECK_LIMIT_MS = 25.0  # a stray match must not decide the agreement
_MIN_CHECKED = 30
_CHECK_FLOOR_MS = 0.5  # one sample; rounding is the same in both bands, so agreement on less than this means nothing
_UNMATCHED_SEC = 0.005   # error of a beat that could not be timed finely, as in ``hrv_compare``


@dataclass(frozen=True)
class Typical:
    """The middle size of the deviations, early or late: half of the beats are closer to the expected time. NaN: too
    few beats, or for the noise unknown timing errors."""

    ms: float
    pct: float  # of the expected interval, which makes different heart rates easier to compare
    noise_ms: float  # what errors in timing the sounds would give with a perfectly regular heart
    beats: int


@dataclass(frozen=True)
class IntervalDeviation:
    """One value per interval. NaN *expected_ms* where the interval or too many beside it are unusable."""

    start: np.ndarray  # seconds
    end: np.ndarray
    interval_ms: np.ndarray
    expected_ms: np.ndarray
    noise_ms: np.ndarray  # standard deviation to expect from timing errors; NaN if unknown
    usable: np.ndarray  # intervals that fit the rhythm and are not in doubt

    @property
    def ms(self) -> np.ndarray:
        """Positive: longer than expected, so its second sound came late."""
        return self.interval_ms - self.expected_ms

    def offset(self) -> Tuple[float, float]:
        """The middle deviation with its sign, in ms and in percent of the expected interval."""
        known = np.isfinite(self.expected_ms)
        if known.sum() < MIN_BEATS:
            return float("nan"), float("nan")
        return float(np.median(self.ms[known])), float(np.median(100.0 * self.ms[known] / self.expected_ms[known]))

    def typical(self, start: float = -np.inf, end: float = np.inf) -> Typical:
        """Over the intervals that lie wholly between *start* and *end* seconds."""
        keep = np.isfinite(self.expected_ms) & (self.start >= start) & (self.end <= end)
        n = int(keep.sum())
        if n < MIN_BEATS:
            return Typical(np.nan, np.nan, np.nan, n)
        size = np.abs(self.ms[keep])
        return Typical(float(np.median(size)), float(np.median(100.0 * size / self.expected_ms[keep])),
                       float(_NORMAL_MEDIAN * np.median(self.noise_ms[keep])), n)


@dataclass(frozen=True)
class Systole:
    """The S1-S2 intervals of a recording."""

    deviation: IntervalDeviation  # from ``expected_systole_ms``
    beat_to_beat: Typical  # deviation from the beats around each beat instead
    agreement: Optional[float]  # how far *beat_to_beat* can be trusted, see ``systole_deviation``


def expected_systole_ms(bpm):
    """Time from S1 to S2 at a heart rate.

    From 3,101 heart sound recordings with expert-reviewed labels (CirCor DigiScope, children): S1 184 - 0.65 BPM plus
    systole 215 - 0.70 BPM. On 83 labelled recordings of other people it was right within 8 ms in the median at any rate
    from 45 to 190 BPM, better than Weissler's equations, which are for rest and start at the Q wave of an ECG.
    """
    return 399.0 - 1.35 * np.asarray(bpm, dtype=np.float64)


def _nothing() -> IntervalDeviation:
    empty = np.empty(0)
    return IntervalDeviation(empty, empty, empty, empty, empty, np.empty(0, dtype=bool))


def _expected(rr: np.ndarray) -> np.ndarray:
    """Median of the mirrored neighbours of each interval; *rr* is NaN where unusable."""
    n = len(rr)
    padded = np.r_[np.full(NEIGHBOURS, np.nan), rr, np.full(NEIGHBOURS, np.nan)]
    at = np.arange(n)[:, None] + NEIGHBOURS
    steps = np.arange(1, NEIGHBOURS + 1)
    before, after = padded[at - steps], padded[at + steps]
    paired = np.isfinite(before) & np.isfinite(after)
    known = np.isfinite(rr) & (paired.sum(axis=1) >= MIN_PAIRS)
    out = np.full(n, np.nan)
    if known.any():
        both = np.where(np.c_[paired, paired], np.c_[before, after], np.nan)[known]
        out[known] = np.nanmedian(both, axis=1)
    return out


def rr_deviation(
    times: np.ndarray, usable: np.ndarray, error: Optional[np.ndarray] = None, cuts: Sequence[float] = (),
) -> IntervalDeviation:
    """From S1 times in seconds, which intervals between them are usable (see ``engine.metrics.usable_intervals``) and
    the expected error of each time. Nothing is measured across a cut."""
    times = np.asarray(times, dtype=np.float64)
    rows = []
    for beats in piece_slices(times, cuts) if len(times) else ():
        t, ok = times[beats], np.asarray(usable, dtype=bool)[beats.start : beats.stop - 1]
        rr = 1000.0 * np.diff(t)
        if error is None:
            noise = np.full(len(rr), np.nan)
        else:
            each = np.minimum(np.asarray(error, dtype=np.float64)[beats], _UNMATCHED_SEC)
            noise = 1000.0 * _EXPECTED_NOISE * np.hypot(each[:-1], each[1:])
        rows.append((t[:-1], t[1:], rr, _expected(np.where(ok, rr, np.nan)), noise, ok))
    if not rows:
        return _nothing()
    return IntervalDeviation(*(np.concatenate(column) for column in zip(*rows)))


def _systoles(spans: an.Spans, cuts: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Centres of each S1 and of the S2 that follows it, where one does before the next S1."""
    s1 = np.array([s.center for s in spans if s.kind == an.S1], dtype=np.float64)
    s2 = np.array([s.center for s in spans if s.kind == an.S2], dtype=np.float64)
    if not len(s1) or not len(s2):
        return np.empty(0), np.empty(0)
    at = np.searchsorted(s2, s1)
    near = s2[np.minimum(at, len(s2) - 1)]
    own = (at < len(s2)) & (near < np.r_[s1[1:], np.inf]) & (piece_index(near, cuts) == piece_index(s1, cuts))
    for region in (s for s in spans if s.kind in an.REGIONS):
        own &= ~((s1 < region.end) & (near > region.start))
    return s1[own], near[own]


def _bpm_at(spans: an.Spans, at: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    """Heart rate around each time: from the median of the 17 nearest S1-S1 intervals in the same piece. Labels that
    are missing here and there hardly change it. NaN with fewer than 8 plausible ones."""
    s1 = np.array([s.center for s in spans if s.kind == an.S1], dtype=np.float64)
    out = np.full(len(at), np.nan)
    piece = piece_index(at, cuts)
    for beats in piece_slices(s1, cuts) if len(s1) else ():
        t = s1[beats]
        rr = np.diff(t)
        rr[(rr < _RR_SEC[0]) | (rr > _RR_SEC[1])] = np.nan
        for i in np.flatnonzero(piece == piece_index(t[:1], cuts)[0]):
            k = int(np.searchsorted(t, at[i])) - 1
            near = rr[max(0, k - NEIGHBOURS) : k + NEIGHBOURS + 1]
            near = near[np.isfinite(near)]
            if len(near) >= 2 * MIN_PAIRS:
                out[i] = 60.0 / np.median(near)
    return out


def _band(samples: np.ndarray, rate: float, band_hz: Tuple[float, float]) -> np.ndarray:
    return sosfiltfilt(butter(4, band_hz, btype="band", fs=rate, output="sos"), samples)


def _expected_systole(ms: np.ndarray, start: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    """``_expected`` among the timed beats, which are often scattered. An S1-S2 interval changes so slowly with the
    heart rate that uneven spacing does not matter. NaN where the interval is too far off to be one."""
    out = np.full(len(ms), np.nan)
    timed = np.flatnonzero(np.isfinite(ms))
    at = start[timed]
    apart = (np.diff(at) > _MAX_UNTIMED_SEC) | (np.diff(piece_index(at, cuts)) != 0)
    for run in np.split(timed, np.flatnonzero(apart) + 1):
        out[run] = _expected(ms[run])
    return np.where(np.abs(ms - out) <= _MAX_SYSTOLE_DEVIATION * out, out, np.nan)


def _time_systoles(samples, rate: float, s1, s2, cuts) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Start and end in seconds, length and expected length in ms of each S1-S2 interval. The length is NaN where either
    sound does not match those of the beats around it."""
    start, error1 = refine_beat_times(samples, rate, s1, cuts)
    end, error2 = refine_beat_times(samples, rate, s2, cuts)
    ms = np.where(np.isfinite(error1) & np.isfinite(error2), 1000.0 * (end - start), np.nan)
    return start, end, ms, _expected_systole(ms, start, cuts)


def _agreement(samples, rate: float, s1, s2, cuts, expected: np.ndarray) -> Optional[float]:
    """Correlation of the deviations timed in each of ``_CHECK_BANDS_HZ``, on a sample of a long recording."""
    if np.isfinite(expected).sum() < _MIN_CHECKED:
        return None
    if len(s1) > _CHECK_BLOCKS * _CHECK_BLOCK_BEATS:
        first = np.linspace(0, len(s1) - _CHECK_BLOCK_BEATS, _CHECK_BLOCKS).astype(int)
        # A cut before each block keeps it apart from the one before.
        cuts = tuple(sorted({*cuts, *(float(0.5 * (s2[i - 1] + s1[i])) for i in first[1:])}))
        chosen = (first[:, None] + np.arange(_CHECK_BLOCK_BEATS)).ravel()
        s1, s2, expected = s1[chosen], s2[chosen], expected[chosen]
    parts = []
    for band in _CHECK_BANDS_HZ:
        _, _, ms, usual = _time_systoles(_band(samples, rate, band), rate, s1, s2, cuts)
        parts.append(ms - usual)
    both = np.all([np.abs(p) < _CHECK_LIMIT_MS for p in parts], axis=0) & np.isfinite(expected)
    if both.sum() < _MIN_CHECKED:
        return None
    spread = np.cov(parts[0][both], parts[1][both])
    return float(spread[0, 1] / np.sqrt(np.prod(np.diag(spread) + _CHECK_FLOOR_MS**2)))


def systole_deviation(
    spans: an.Spans, signal: Optional[AudioSignal], cuts: Sequence[float] = (),
    beats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Systole:
    """S1-S2 deviation of the sounds in *spans*, and how much it varies from beat to beat.

    *beats* holds S1 times and which intervals between them the detector does not doubt; the others are left out.
    ``agreement`` compares the beat-to-beat variation timed on the low and on the high part of the sounds alone. It is
    their correlation: near 1 the variation is real, near 0 it is mostly timing error. None if too few beats could be timed
    in both. A change in the sounds' own shape can still pass for a change in timing.
    """
    s1, s2 = _systoles(spans, cuts)
    if beats is not None and len(beats[0]) > 1:
        inside = np.searchsorted(beats[0], 0.5 * (s1 + s2)) - 1
        known = (inside >= 0) & (inside < len(beats[1]))
        known &= np.asarray(beats[1], dtype=bool)[np.clip(inside, 0, len(beats[1]) - 1)]
        s1, s2 = s1[known], s2[known]
    if signal is None or not len(s1) or signal.sample_rate <= 2 * _CHECK_BANDS_HZ[1][1]:
        return Systole(_nothing(), _nothing().typical(), None)
    step = max(1, int(signal.sample_rate // _RATE_HZ))
    samples = np.asarray(signal.samples, dtype=np.float64)
    if step > 1:
        samples = resample_poly(samples, 1, step)
    rate = signal.sample_rate / step
    # Labels a few ms off would smear the average sound that each one is matched to, the high frequencies most.
    low = _band(samples, rate, _ALIGN_BAND_HZ)
    s1, s2 = (refine_beat_times(low, rate, t, cuts)[0] for t in (s1, s2))
    start, end, ms, expected = _time_systoles(samples, rate, s1, s2, cuts)
    unknown, timed = np.full(len(ms), np.nan), np.isfinite(ms)
    beside = IntervalDeviation(start, end, 1000.0 * (end - start), expected, unknown, timed)
    formula = np.where(np.isfinite(expected), expected_systole_ms(_bpm_at(spans, 0.5 * (start + end), cuts)), np.nan)
    return Systole(replace(beside, expected_ms=formula), beside.typical(),
                   _agreement(samples, rate, s1, s2, cuts, expected))
