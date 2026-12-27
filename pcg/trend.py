"""Where the heart rate is rising, level or falling, ignoring brief dips and bumps.

Beat-to-beat variability depends on more than the rate: 140 BPM on the way up to a peak and 140 BPM on the way
down from it are different states of the heart. The segments tell them apart, and so does the peak: at the same
BPM, variability stays lower for a while after a hard effort than it was before.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from pcg.engine.math_utils import piece_index, spans_cut

RISING, LEVEL, FALLING = "rising", "level", "falling"
PLATEAU = "plateau"  # a level stretch marked by hand, to compare its HRV with that of another; never automatic
_MEDIAN_SEC = 31  # ignores spikes shorter than half of this
_SMOOTH_SEC = 8.0
_MIN_CHANGE = 20.0  # BPM over a whole rise or fall; an unsteady heart rate wanders by less
_MIN_RANGE_SHARE = 1 / 3  # of the recording's range that it must also cover, so that a dip does not split a climb
_MIN_SLOPE = 4.0  # BPM per minute; slower parts, such as plateaus, are level
_MIN_SEC = 30.0
_MIN_DIRECTNESS = 0.4  # share of all its up and down movement that a rise or fall keeps in the end
_MIN_MARK_SEC = 1.0  # a shorter mark is a slip of the hand
_MAX_GAP_SEC = 10.0  # segments end where BPM is missing for longer


@dataclass(frozen=True)
class TrendSegment:
    start: float  # seconds
    end: float
    trend: str
    start_bpm: float  # of the smoothed curve
    end_bpm: float
    by_hand: bool = False


@dataclass(frozen=True)
class TrendMark:
    """A stretch whose trend was set by hand, which overrides the automatic one."""

    start: float  # seconds
    end: float
    trend: str


TRENDS = (RISING, LEVEL, FALLING, PLATEAU)
Marks = Tuple[TrendMark, ...]


@dataclass(frozen=True)
class Peak:
    """The highest point of the smoothed curve."""

    time: float  # seconds
    bpm: float
    # The stretch around it without cuts: how long before or after the peak other times are is unknown
    since: float = -np.inf
    until: float = np.inf

    def reaches(self, t: float) -> bool:
        return self.since <= t <= self.until


def _smoothed(times: np.ndarray, bpm: np.ndarray, cuts: Sequence[float]) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Each stretch without gaps or *cuts*, sampled once a second and smoothed; NaN marks missing BPM."""
    times, bpm = np.asarray(times, dtype=np.float64), np.asarray(bpm, dtype=np.float64)
    known = np.isfinite(bpm)
    times, bpm = times[known], bpm[known]
    ends = np.flatnonzero((np.diff(times) > _MAX_GAP_SEC) | spans_cut(times, cuts)) + 1
    for t, y in zip(np.split(times, ends), np.split(bpm, ends)):
        if len(t) and t[-1] - t[0] >= _MIN_SEC:
            grid = np.arange(t[0], t[-1], 1.0)
            steady = median_filter(np.interp(grid, t, y), _MEDIAN_SEC, mode="nearest")
            yield grid, gaussian_filter1d(steady, _SMOOTH_SEC, mode="nearest")


def _turning_points(y: np.ndarray, reversal: float) -> List[int]:
    """Indices of the highs and lows that *y* leaves by at least *reversal*, and of its ends."""
    points, high, low, direction = [0], 0, 0, 0
    for i in range(1, len(y)):
        high = i if y[i] > y[high] else high
        low = i if y[i] < y[low] else low
        if direction >= 0 and y[high] - y[i] >= reversal:
            points.append(high)
            direction, low = -1, i
        elif direction <= 0 and y[i] - y[low] >= reversal:
            points.append(low)
            direction, high = 1, i
        elif direction == 0:
            continue
        if direction == 1:
            low = i
        else:
            high = i
    last = high if direction == 1 else low
    return sorted({*points, last, len(y) - 1})


def _moving_part(y: np.ndarray) -> Tuple[int, int]:
    """First and last index of the part of a climb *y*, sampled once a second, that most outpaces a slow drift."""
    ahead = y - np.arange(len(y)) * _MIN_SLOPE / 60.0
    lowest = np.minimum.accumulate(ahead)
    last = int(np.argmax(ahead - lowest))
    return int(np.argmin(ahead[: last + 1])), last


def _segments(t: np.ndarray, smooth: np.ndarray, reversal: float) -> List[TrendSegment]:
    """Segments of one stretch from ``_smoothed``."""
    out: List[TrendSegment] = []

    def add(a: int, b: int, trend: str) -> None:
        if b > a:
            out.append(TrendSegment(float(t[a]), float(t[b]), trend, float(smooth[a]), float(smooth[b])))

    done = 0
    turns = _turning_points(smooth, reversal)
    for a, b in zip(turns[:-1], turns[1:]):
        change = smooth[b] - smooth[a]
        if abs(change) < reversal:
            continue
        first, last = _moving_part(np.sign(change) * smooth[a : b + 1])
        a, b = a + first, a + last
        moved = abs(smooth[b] - smooth[a])
        direct = moved >= _MIN_DIRECTNESS * np.sum(np.abs(np.diff(smooth[a : b + 1])))
        if t[b] - t[a] >= _MIN_SEC and moved >= _MIN_CHANGE and direct:
            add(done, a, LEVEL)
            add(a, b, RISING if change > 0 else FALLING)
            done = b
    add(done, len(t) - 1, LEVEL)
    return out


def _stretches(
    times: np.ndarray, bpm: np.ndarray, cuts: Sequence[float],
) -> List[Tuple[np.ndarray, np.ndarray, List[TrendSegment]]]:
    smoothed = list(_smoothed(times, bpm, cuts))
    if not smoothed:
        return []
    bpm_range = max(float(y.max()) for _, y in smoothed) - min(float(y.min()) for _, y in smoothed)
    reversal = max(_MIN_CHANGE, _MIN_RANGE_SHARE * bpm_range)
    return [(t, y, _segments(t, y, reversal)) for t, y in smoothed]


def _outside(pieces: Iterable, a: float, b: float) -> List:
    """*pieces* (segments or marks) without what lies between *a* and *b*."""
    out = []
    for p in pieces:
        if p.end <= a or p.start >= b:
            out.append(p)
            continue
        if p.start < a:
            out.append(replace(p, end=a))
        if p.end > b:
            out.append(replace(p, start=b))
    return out


def paint(marks: Marks, trend: str, a: float, b: float, duration: float) -> Marks:
    """*marks* with everything between *a* and *b* set to *trend*."""
    a, b = max(0.0, min(a, b)), min(duration, max(a, b))
    if b - a < _MIN_MARK_SEC:
        return marks
    kept = _outside(marks, a, b)
    touching = [m for m in kept if m.trend == trend and (m.end == a or m.start == b)]
    a, b = min([a, *(m.start for m in touching)]), max([b, *(m.end for m in touching)])
    kept = [m for m in kept if m not in touching and m.end - m.start >= _MIN_MARK_SEC]
    return tuple(sorted([*kept, TrendMark(a, b, trend)], key=lambda m: m.start))


def _with_marks(segments: List[TrendSegment], marks: Marks, t: np.ndarray, smooth: np.ndarray) -> List[TrendSegment]:
    """The automatic *segments* overridden by *marks*, joining neighbours that now have the same trend."""
    for m in marks:
        segments = _outside(segments, m.start, m.end)
    segments += [TrendSegment(m.start, m.end, m.trend, 0.0, 0.0, by_hand=True) for m in marks]
    out: List[TrendSegment] = []
    for s in sorted((s for s in segments if s.end - s.start >= _MIN_MARK_SEC), key=lambda s: s.start):
        if out and out[-1].trend == s.trend and s.start - out[-1].end < _MIN_MARK_SEC:
            out[-1] = replace(out[-1], end=s.end, by_hand=out[-1].by_hand or s.by_hand)
        else:
            out.append(s)
    return [replace(s, start_bpm=float(np.interp(s.start, t, smooth)), end_bpm=float(np.interp(s.end, t, smooth)))
            for s in out]


def bpm_trend(
    times: np.ndarray, bpm: np.ndarray, marks: Marks = (), cuts: Sequence[float] = (),
) -> Tuple[TrendSegment, ...]:
    """Rising, level and falling segments of a BPM curve; NaN marks stretches without BPM. *marks* override them.

    A segment never follows the curve across one of the *cuts* (seconds), but a mark may.
    """
    stretches = _stretches(times, bpm, cuts)
    segments = [s for _, _, segments in stretches for s in segments]
    if marks and stretches:
        t, smooth = (np.concatenate([x[i] for x in stretches]) for i in (0, 1))
        segments = _with_marks(segments, marks, t, smooth)
    return tuple(segments)


def bpm_peak(
    times: np.ndarray, bpm: np.ndarray, marks: Marks = (), cuts: Sequence[float] = (),
) -> Optional[Peak]:
    """The recording's highest heart rate, ignoring spikes, or None if it never clearly rises or falls."""
    best = None
    moves = any(s.trend in (RISING, FALLING) for s in bpm_trend(times, bpm, marks, cuts))
    for t, smooth, _ in _stretches(times, bpm, cuts):
        i = int(np.argmax(smooth))
        if best is None or smooth[i] > best.bpm:
            edges = np.r_[-np.inf, cuts, np.inf]
            piece = int(piece_index(t[i], cuts))
            best = Peak(float(t[i]), float(smooth[i]), float(edges[piece]), float(edges[piece + 1]))
    return best if moves else None


def split_at_peak(segments: Iterable[TrendSegment], peak: Peak) -> Iterator[TrendSegment]:
    """*segments* with the one around *peak* cut in two."""
    for s in segments:
        if s.start < peak.time < s.end:
            yield replace(s, end=peak.time, end_bpm=peak.bpm)
            yield replace(s, start=peak.time, start_bpm=peak.bpm)
        else:
            yield s
