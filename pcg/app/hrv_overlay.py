"""HRV drawn over the heart-rate graph, on a scale of its own along the right edge.

The scale lies inside the plot, because an axis beside it would shift this lane's time against the others.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import theme
from .lanes import Lane
from .theme import qcolor

HRV_RMSSD = "RMSSD (ms, right scale)"
HRV_SDNN = "SDNN (ms, right scale)"
_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500)
_REACH_SEC = 5.0  # how far from the middle of a 40-beat window its value is read out


class _Scale(QtWidgets.QGraphicsItem):
    """Tick labels in the pixels of the view box it belongs to. It takes no mouse input."""

    WIDTH = 40

    def __init__(self, view: pg.ViewBox):
        super().__init__(view)
        self._area = QtCore.QRectF()
        self._ticks: List[Tuple[float, str]] = []
        self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.setZValue(45)

    def set(self, width: float, height: float, ticks: List[Tuple[float, str]]) -> None:
        self.prepareGeometryChange()
        self._area = QtCore.QRectF(width - self.WIDTH, 0, self.WIDTH, height)
        self._ticks = ticks
        self.update()

    def boundingRect(self) -> QtCore.QRectF:
        return self._area

    def paint(self, p: QtGui.QPainter, *_args) -> None:
        r = self._area
        p.fillRect(r, qcolor(theme.SURFACE_0, 150))
        p.setFont(theme.mono_font(8))
        p.setPen(qcolor(theme.TEXT_2))
        right = QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        p.drawText(QtCore.QRectF(r.left(), 2, r.width() - 4, 14), right, "HRV")
        for share, text in self._ticks:
            y = r.height() * (1.0 - share)
            if 24 < y < r.height() - 7:
                p.drawLine(QtCore.QPointF(r.right() - 4, y), QtCore.QPointF(r.right(), y))
                p.drawText(QtCore.QRectF(r.left(), y - 7, r.width() - 7, 14), right, text)


class HrvOverlay:
    def __init__(self, lane: Lane):
        self._lane = lane
        self._view = lane.plot.getViewBox()
        self._curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._styles: Dict[str, theme.TraceStyle] = {}
        self._shown: Dict[str, bool] = {}
        self._scale = _Scale(self._view)
        self._scale.hide()
        self._view.sigYRangeChanged.connect(lambda *_: self._place())
        self._view.sigResized.connect(lambda *_: self._place())

    def clear(self) -> None:
        self._curves, self._shown = {}, {}
        self._draw()

    def set_curves(self, curves: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        """Times (seconds) and values (ms, NaN where unknown) per name."""
        self._curves = curves
        self._draw()

    def show(self, name: str, style: theme.TraceStyle, shown: bool) -> None:
        self._styles[name], self._shown[name] = style, shown
        self._draw()

    def _drawn(self) -> List[str]:
        return [n for n, (_, y) in self._curves.items() if self._shown.get(n) and np.isfinite(y).any()]

    def _draw(self) -> None:
        names = self._drawn()
        for name in (HRV_RMSSD, HRV_SDNN):
            item = self._lane.items.get(name)
            if name not in names:
                if item is not None:
                    self._lane.plot.removeItem(self._lane.items.pop(name))
            elif item is None:
                style = self._styles[name]
                # The dots show single windows, which a line cannot.
                item = pg.PlotDataItem(pen=theme.pen(style), connect="finite", symbol="o", symbolSize=2.5,
                                       symbolPen=None, symbolBrush=qcolor(style.color))
                item.setZValue(6)
                self._lane.items[name] = item
                self._lane.plot.addItem(item, ignoreBounds=True)
        self._scale.setVisible(bool(names))
        self._place()

    def _top(self, names: List[str]) -> float:
        """The value at the upper edge. A few extreme windows may lie above it."""
        return max(5.0, *(1.2 * float(np.nanpercentile(self._curves[n][1], 98)) for n in names))

    def _place(self) -> None:
        """Put the lines where the scale says, whatever BPM range the lane shows."""
        names = self._drawn()
        if not names:
            return
        low, high = self._view.viewRange()[1]
        top = self._top(names)
        for name in names:
            t, y = self._curves[name]
            self._lane.items[name].setData(t, low + y / top * (high - low))
        step = next((s for s in _STEPS if top / s <= 5), _STEPS[-1])
        ticks = [(v / top, str(v)) for v in range(0, int(top) + 1, step)]
        self._scale.set(self._view.width(), self._view.height(), ticks)

    def text_at(self, at: float) -> str:
        """The shown values at *at* seconds, one per line."""
        lines = []
        for name in self._drawn():
            t, y = self._curves[name]
            i = int(np.argmin(np.abs(t - at)))
            if abs(t[i] - at) <= _REACH_SEC and np.isfinite(y[i]):
                lines.append(f"{name.split()[0]} {y[i]:.1f} ms")
        return "\n".join(lines)
