"""A lane of interval deviations: one stem per beat, up from zero when longer than expected, down when shorter."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg

from pcg.interval_deviation import IntervalDeviation

from . import theme
from .lane_stack import LaneStack
from .theme import qcolor

RR_DEVIATION = "RR deviation"
SYSTOLE_DEVIATION = "S1-S2 deviation"
_STEMS, _ZERO = "_stems", "_zero"
_REACH_SEC = 1.0  # how far from a beat its value is read out


class DeviationLane:
    def __init__(self, stack: LaneStack, lane: str, trace: str, label: str, least_range_ms: float):
        """*trace* names it in the legend and *label* in readouts. The graph covers at least *least_range_ms* either
        way, so that a very regular heart does not look irregular."""
        self._stack, self._trace, self._label, self._least_range = stack, trace, label, least_range_ms
        self._lane = stack.lanes[lane]
        self._data: Optional[IntervalDeviation] = None
        self._known = np.empty(0, dtype=np.intp)
        self._style: Optional[theme.TraceStyle] = None
        self._shown = False

    def clear(self) -> None:
        self._shown = False
        self.set_data(None)

    def set_data(self, data: Optional[IntervalDeviation]) -> None:
        if data is self._data and data is not None:
            return
        self._data = data
        self._known = np.empty(0, dtype=np.intp) if data is None else np.flatnonzero(np.isfinite(data.expected_ms))
        self._remove()
        self._draw()

    def show(self, style: theme.TraceStyle, shown: bool) -> None:
        self._style, self._shown = style, shown
        self._draw()

    def _remove(self) -> None:
        for name in (self._trace, _STEMS, _ZERO):
            item = self._lane.items.pop(name, None)
            if item is not None:
                self._lane.plot.removeItem(item)

    def _draw(self) -> None:
        if not self._shown or not len(self._known):
            self._remove()
        elif self._trace not in self._lane.items and self._stack.is_visible(self._lane.name):
            self._add()

    def _add(self) -> None:
        t, y = self._data.end[self._known], self._data.ms[self._known]
        zero = pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(theme.TEXT_3, width=1))
        stems = pg.PlotDataItem(np.repeat(t, 2), np.c_[np.zeros(len(y)), y].ravel(), connect="pairs",
                                pen=pg.mkPen(qcolor(self._style.color, 130), width=1))
        dots = pg.PlotDataItem(t, y, pen=None, symbol="o", symbolSize=3, symbolPen=None,
                               symbolBrush=qcolor(self._style.color))
        # Zero stays in the middle, and a few extreme beats may lie outside.
        reach = max(self._least_range, 1.2 * float(np.percentile(np.abs(y), 99)))
        dots.dataBounds = lambda ax, frac=1.0, orthoRange=None: (
            (float(t[0]), float(t[-1])) if ax == 0 else (-reach, reach))
        for name, item in ((_ZERO, zero), (_STEMS, stems), (self._trace, dots)):
            self._lane.items[name] = item
            self._lane.plot.addItem(item, ignoreBounds=name != self._trace)

    def text_at(self, at: float, *, full: bool = False) -> str:
        """The shown deviation of the beat nearest to *at* seconds; with *full*, also what it is made of."""
        if not self._shown or not len(self._known):
            return ""
        i = self._known[np.argmin(np.abs(self._data.end[self._known] - at))]
        if abs(self._data.end[i] - at) > _REACH_SEC:
            return ""
        ms, expected = self._data.ms[i], self._data.expected_ms[i]
        text = f"{self._label} {ms:+.0f} ms ({100.0 * ms / expected:+.1f}%)"
        return f"{text}\n{self._data.interval_ms[i]:.0f} ms, expected {expected:.0f} ms" if full else text
