"""Plots repaint only what is uncovered, and still look as if everything had been painted."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from pcg.app import theme
from pcg.app.items import BandsItem, EnvelopeItem, PlotAxis, SpanRowsItem, TimeAxis, palette_row
from pcg.app.lanes import follow_line


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _plot(app, axis=PlotAxis):
    plot = pg.PlotItem(axisItems={side: axis(side) for side in ("left", "bottom")})
    plot.showGrid(x=True, y=True, alpha=0.5)
    for side in ("left", "bottom"):
        theme.style_axis(plot.getAxis(side))
    widget = pg.PlotWidget(plotItem=plot, background=theme.SURFACE_0)
    widget.resize(900, 300)
    widget.show()
    plot.setXRange(0, 60, padding=0)
    plot.setYRange(0, 4, padding=0)
    app.processEvents()
    return plot, widget


def _pixels(image: QtGui.QImage) -> np.ndarray:
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB32)
    return np.array(image.constBits()).reshape(image.height(), image.width(), 4)[:, :, :3].astype(int)


def test_grid_looks_like_the_one_pyqtgraph_draws(app):
    ours, theirs = (_pixels(_plot(app, axis)[1].grab().toImage()) for axis in (PlotAxis, pg.AxisItem))
    assert len(np.unique(ours.reshape(-1, 3), axis=0)) > 3
    assert np.abs(ours - theirs).max() <= 3  # blending rounds differently


@pytest.mark.parametrize("width", [2.0, 60.0, 400.0])
def test_a_strip_repainted_alone_matches_its_surroundings(app, width):
    plot, widget = _plot(app, TimeAxis)
    rng = np.random.default_rng(0)
    y = np.abs(rng.standard_normal(80_000)).astype(np.float32)
    starts = np.arange(0.0, 400.0, 0.4)
    for item in (
        EnvelopeItem(0.0, 0.005, y, pg.mkPen(theme.ENVELOPE), fill=theme.qcolor(theme.ENVELOPE_FILL)),
        EnvelopeItem(0.0, 0.005, y / 2, pg.mkPen(theme.METRIC)),
        SpanRowsItem([palette_row(starts, starts + 0.2, ["S1", "S2"] * 500, 3.0, 3.5),
                      palette_row(starts, starts + 0.3, ["S1", "S2"] * 500, 3.5, 3.9, outline=theme.ISSUE)]),
        BandsItem([1.0, 20.0], [1.5, 30.0], theme.ISSUE),
    ):
        plot.addItem(item)
    plot.setXRange(0, width, padding=0)
    plot.setYRange(0, 4, padding=0)
    app.processEvents()
    viewport = widget.viewport()
    whole = _pixels(viewport.grab().toImage())
    for x in range(70, viewport.width() - 20, 37):
        strip = QtCore.QRect(x, 0, 3, viewport.height())
        differs = np.abs(_pixels(viewport.grab(strip).toImage()) - whole[:, x : x + 3]).max(axis=2)
        # Blending rounds differently, and Qt itself moves a few pixels of a slanted line or outline that it clips.
        assert (differs > 3).sum() <= 9, (x, np.argwhere(differs > 3)[:5])


def test_playhead_moves_only_when_it_would_be_seen_to(app):
    plot, _widget = _plot(app)
    line, view = pg.InfiniteLine(10.0, angle=90), plot.getViewBox()
    pixel = 60.0 / view.width()
    follow_line(line, view, 10.0 + 0.1 * pixel)
    assert line.value() == 10.0
    follow_line(line, view, 10.0 + pixel)
    assert line.value() == 10.0 + pixel
