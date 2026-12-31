"""Marking rises and falls by holding an arrow key and dragging along the heart-rate graph."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from pcg import annotation as an
from pcg import recording_metadata
from pcg.analysis import Library
from pcg.app import theme
from pcg.app.lane_stack import RR_LANE
from pcg.app.plot_renderer import BPM_TREND, PSEUDO_TRACES
from pcg.app.deviation_lane import RR_DEVIATION
from pcg.app.state import AnnotationDoc, Settings
from pcg.app.workspace import Workspace
from pcg.present import Trace
from pcg.interval_deviation import rr_deviation
from pcg.trend import FALLING, LEVEL, PLATEAU, RISING

KEY, LEFT = QtCore.Qt.Key, QtCore.Qt.MouseButton.LeftButton


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    ws = Workspace(settings, Library(tmp_path / "library"))
    trace = Trace("BPM", "Result", "bpm", "line", np.arange(0.0, 700.0), np.full(700, 120.0))
    ws.analysis = SimpleNamespace(trace=lambda name: trace if name == "BPM" else None, duration_sec=700, traces=(), cuts=())
    ws.fingerprint = "recording-one"
    ws.recording_panel.load_recording()
    lane = ws.lanes["bpm"]
    lane.items["BPM"] = pg.PlotDataItem(trace.x, trace.y)
    lane.plot.addItem(lane.items["BPM"])
    ws.renderer.metas = {m.name: m for m in PSEUDO_TRACES if m.name == BPM_TREND}
    monkeypatch.setattr(ws.renderer, "fill_legends", lambda: None)
    monkeypatch.setattr(ws, "trend_marks_changed", lambda: None)
    ws.resize(1500, 900)
    ws.show()
    ws.lanes["states"].plot.setXRange(0, 700, padding=0)
    lane.plot.setYRange(100, 140, padding=0)
    app.processEvents()
    yield ws
    ws.analysis = None
    ws.doc = None
    ws.close()
    app.processEvents()


def drag(ws, key, start, end, release_early=False):
    lane = ws.lanes["bpm"]
    viewport = lane.widget.viewport()

    def pixel(t):
        return lane.widget.mapFromScene(lane.plot.getViewBox().mapViewToScene(QtCore.QPointF(t, 110)))

    QtTest.QTest.keyPress(ws, key)
    QtTest.QTest.mousePress(viewport, LEFT, pos=pixel(start))
    for t in ((start + end) / 2, end):
        pos = pixel(t)
        QtWidgets.QApplication.sendEvent(viewport, QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove, QtCore.QPointF(pos), QtCore.QPointF(viewport.mapToGlobal(pos)),
            QtCore.Qt.MouseButton.NoButton, LEFT, QtCore.Qt.KeyboardModifier.NoModifier))
    assert "_trend_preview" in lane.items
    if release_early:
        QtTest.QTest.keyRelease(ws, key)
    QtTest.QTest.mouseRelease(viewport, LEFT, pos=pixel(end))
    QtTest.QTest.keyRelease(ws, key)
    assert "_trend_preview" not in lane.items and ws.trend_editor.held is None


def marks(ws):
    """The marks as saved on disk."""
    saved = recording_metadata.load(ws.library.root, ws.fingerprint)
    return [(m.trend, pytest.approx(m.start, abs=2), pytest.approx(m.end, abs=2))
            for m in recording_metadata.trend_marks(saved)]


def test_arrow_and_drag_marks_saves_and_reloads(workspace):
    ws = workspace
    at = ws.player.position
    drag(ws, KEY.Key_Up, 100, 300)
    drag(ws, KEY.Key_Down, 500, 300, release_early=True)
    drag(ws, KEY.Key_Left, 200, 250)
    expected = [(RISING, 100, 200), (LEVEL, 200, 250), (RISING, 250, 300), (FALLING, 300, 500)]
    assert marks(ws) == expected
    assert ws.player.position == at  # the drag did not scrub
    items = ws.lanes["bpm"].items
    assert len(items["_trend_rising_hand"].row.starts) == 2 and len(items["_trend_falling_hand"].row.starts) == 1

    ws.fingerprint = "recording-two"
    ws.trend_editor.load_recording()
    ws.recording_panel.load_recording()
    assert marks(ws) == [] and not ws.trend_editor.undo()
    ws._update_trend()
    assert not [k for k in items if k.startswith("_trend")]
    ws.fingerprint = "recording-one"
    ws.recording_panel.load_recording()
    assert len(ws.recording_panel.trend_marks()) == 4


def test_right_arrow_marks_a_plateau_and_updates_the_summary(workspace, monkeypatch):
    ws, updates = workspace, []
    monkeypatch.setattr(ws, "trend_marks_changed", lambda: updates.append(len(ws.recording_panel.trend_marks())))
    drag(ws, KEY.Key_Right, 100, 300)
    assert marks(ws) == [(PLATEAU, 100, 300)] and "_trend_plateau_hand" in ws.lanes["bpm"].items
    drag(ws, KEY.Key_Left, 150, 200)
    assert marks(ws) == [(PLATEAU, 100, 150), (LEVEL, 150, 200), (PLATEAU, 200, 300)]
    ws.undo()
    assert updates == [1, 3, 1]


def test_undo_goes_back_through_marks_and_labels_in_order(workspace, monkeypatch):
    ws = workspace
    monkeypatch.setattr(ws, "_on_doc_changed", lambda: None)
    ws.doc = AnnotationDoc(an.Annotation("recording-one", 700, "a.wav"), None, draft=True)

    def place(at):
        ws.doc.apply(lambda s: an.place_sound(s, an.S1, at, 0.1, 700))

    place(1)
    drag(ws, KEY.Key_Up, 100, 300)
    place(2)
    drag(ws, KEY.Key_Down, 300, 500)
    states = []
    for _ in range(5):
        states.append((len(ws.recording_panel.trend_marks()), len(ws.doc.spans)))
        ws.undo()
    assert states == [(2, 2), (1, 2), (1, 1), (0, 1), (0, 0)]
    for expected in reversed(states[:-1]):
        ws.redo()
        assert (len(ws.recording_panel.trend_marks()), len(ws.doc.spans)) == expected


def test_marking_turns_the_shading_on_and_unreadable_details_are_kept(workspace):
    ws = workspace
    ws._on_legend_toggled(BPM_TREND, False)
    drag(ws, KEY.Key_Up, 100, 300)
    assert "_trend_rising_hand" in ws.lanes["bpm"].items

    path = recording_metadata.metadata_path(ws.library.root, ws.fingerprint)
    path.write_text('{"version": 1, "person": {}, "recoveries": {}, "trend": [{"start": 5}]}', encoding="utf-8")
    before = path.read_bytes()
    ws.recording_panel.load_recording()
    drag(ws, KEY.Key_Up, 100, 300)
    assert path.read_bytes() == before and "not saved" in ws.status.text()


def test_rr_deviation_has_its_own_lane_around_zero(workspace):
    ws, lane = workspace, workspace.lanes[RR_LANE]
    meta, = (m for m in PSEUDO_TRACES if m.name == RR_DEVIATION)
    style = theme.assign_styles([meta])[RR_DEVIATION]
    rr = np.full(800, 0.8)
    rr[400] = 0.852
    usable = np.ones(800, dtype=bool)
    usable[500] = False
    times = np.r_[0.0, np.cumsum(rr)]
    data = rr_deviation(times, usable)
    drawn = ws.renderer.deviations[RR_LANE]
    drawn.set_data(data)
    assert RR_DEVIATION not in lane.items
    ws.lane_stack.set_visible(RR_LANE, False)
    drawn.show(style, True)
    assert RR_DEVIATION not in lane.items
    ws.lane_stack.set_visible(RR_LANE, True)
    drawn.show(style, True)
    x, y = lane.items[RR_DEVIATION].getOriginalDataset()
    assert np.isfinite(y).all() and times[501] not in x  # nothing where a beat is in doubt
    assert y[np.searchsorted(x, times[401] - 0.01)] == pytest.approx(52)
    lane.plot.getViewBox().updateAutoRange()
    low, high = lane.plot.getViewBox().viewRange()[1]
    assert low == pytest.approx(-high) and high >= 20
    assert drawn.text_at(times[401]) == "RR +52 ms (+6.5%)"
    assert drawn.text_at(times[401], full=True).endswith("852 ms, expected 800 ms")
    drawn.show(style, False)
    assert not lane.items and not drawn.text_at(times[401])
    drawn.show(style, True)
    drawn.clear()
    assert not lane.items
