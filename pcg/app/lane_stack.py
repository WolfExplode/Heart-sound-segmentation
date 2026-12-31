"""Stacked linked plot lanes: creation, drag-reorder overlays, visibility bar, and Y-axis state."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import theme
from .items import PlotAxis, TimeAxis
from .lanes import Lane, LaneViewBox, follow_line
from .readout import ROW_ANN, ROW_DEF
from .state import Settings
from .theme import qcolor
from .widgets import LaneLegend

STATES_DEFAULT_HEIGHT = 130  # px, until the user drags a handle; the other lanes share the rest
RR_LANE, SYSTOLE_LANE = "rr_deviation", "s1_s2_deviation"
LANE_ORDER = ["states", "signal", "bpm", RR_LANE, SYSTOLE_LANE, "intervals", "scores", "contractility",
              "spectrogram"]
LANE_TITLES = {  # lane -> (title, unit)
    "states": ("States", ""), "signal": ("Signal", ""), "bpm": ("Heart rate", "BPM"),
    "intervals": ("Intervals", "s"), "scores": ("Classifier scores", "%"), RR_LANE: ("RR deviation", "ms"),
    SYSTOLE_LANE: ("S1-S2 deviation", "ms"),
    "contractility": ("Contractility", ""), "spectrogram": ("Spectrogram", "Hz"),
}
DEFAULT_LANES = {"states", "signal", "bpm", RR_LANE, SYSTOLE_LANE}
AXIS_WIDTH = 64  # px; equal on every lane so the plots line up


class LaneStack:
    """Manages the vertical splitter of linked Lanes, drag-reordering, lane chips, and Y ranges."""

    def __init__(
        self,
        owner,
        settings: Settings,
        *,
        on_mouse_moved: Callable[[object, Lane], None],
        on_legend_toggled: Callable[[str, bool], None],
        on_legend_hovered: Callable[[Lane, Optional[str]], None],
        on_lane_toggle_requested: Callable[[str, bool], None],
        on_main_range_changed: Callable,
        on_bpm_range_changed: Callable[[], None],
        signal_y_range: Callable[[], Optional[Tuple[float, float]]],
    ):
        self._owner = owner
        self.settings = settings
        self._on_mouse_moved = on_mouse_moved
        self._on_legend_toggled = on_legend_toggled
        self._on_legend_hovered = on_legend_hovered
        self._on_lane_toggle_requested = on_lane_toggle_requested
        self._on_main_range_changed = on_main_range_changed
        self._on_bpm_range_changed = on_bpm_range_changed
        self._signal_y_range = signal_y_range

        self.lanes: Dict[str, Lane] = {}
        self.lane_vis: Dict[str, bool] = settings.lane_visibility()
        self.lane_order: List[str] = settings.lane_order()
        self._y_manual: Dict[str, List[float]] = {}

        self._ghost: Optional[QtWidgets.QLabel] = None
        self._dim: Optional[QtWidgets.QFrame] = None
        self._ghost_grab = 0

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.splitter.setHandleWidth(3)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.splitterMoved.connect(self._save_lane_heights)

        # Frameless overlay windows avoid stale paint trails when dragging over plot views.
        self.drop_line = self._overlay_window(QtWidgets.QFrame())
        self.drop_line.setObjectName("dropLine")
        self.drop_line.setFixedHeight(3)

        self.lane_bar = QtWidgets.QFrame()
        self.lane_bar.setObjectName("laneBar")
        self._lane_bar_lay = QtWidgets.QHBoxLayout(self.lane_bar)
        self._lane_bar_lay.setContentsMargins(10, 4, 10, 4)
        self._lane_bar_lay.setSpacing(6)

        for name in LANE_ORDER:
            self.ensure_lane(name)

    # ── Lane creation & ordering ─────────────────────────────────────────
    def ensure_lane(self, name: str) -> Lane:
        if name in self.lanes:
            return self.lanes[name]
        vb = LaneViewBox(self._owner, name)
        # pyqtgraph would move the contents only while painting, which makes it paint every change of range twice.
        vb.sigRangeChanged.connect(lambda *_: vb.updateMatrix() if self.is_visible(name) else None)
        plot = pg.PlotItem(viewBox=vb, axisItems={"left": PlotAxis("left"), "bottom": TimeAxis("bottom")})
        plot.hideButtons()
        left = plot.getAxis("left")
        left.setWidth(AXIS_WIDTH)
        left.enableAutoSIPrefix(False)
        for ax in ("left", "bottom"):
            theme.style_axis(plot.getAxis(ax))
        plot.showGrid(x=True, y=True, alpha=0.5)
        if name == "spectrogram":
            plot.setYRange(0, 1000, padding=0)
        elif name == "states":
            plot.setYRange(ROW_ANN[0] - 0.05, ROW_DEF[1] + 0.05, padding=0)
            plot.showGrid(x=True, y=False, alpha=0.5)
            theme.style_axis(left, mono=False)
            left.setTicks([[(0.5, "Annotation"), (1.65, "Analysis"), (1.075, "Disagree"), (2.225, "Defects"),
                            (-0.55, "Before repair")]])
        else:
            plot.enableAutoRange(axis="y", enable=True)
            plot.setAutoVisible(y=False)  # fit whole recording so panning never rescales
        lane = Lane(name, plot)
        lane.widget = pg.PlotWidget(plotItem=plot)
        lane.widget.setMinimumHeight(40)
        lane.widget.scene().sigMouseMoved.connect(lambda pos, lane=lane: self._on_mouse_moved(pos, lane))
        lane.playhead = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.PLAYHEAD, width=1))
        lane.playhead.setZValue(50)
        lane.region = pg.LinearRegionItem(brush=qcolor(theme.ACCENT, 40), pen=qcolor(theme.ACCENT, 120), movable=False)
        lane.region.hide()
        plot.addItem(lane.playhead, ignoreBounds=True)
        plot.addItem(lane.region, ignoreBounds=True)
        if name == "bpm":
            vb.sigXRangeChanged.connect(lambda *_: self._on_bpm_range_changed())
        title, unit = LANE_TITLES.get(name, (name.replace("_", " ").capitalize(), ""))
        lane.legend = LaneLegend(title, unit)
        lane.legend.toggled.connect(self._on_legend_toggled)
        lane.legend.hovered.connect(lambda trace, lane=lane: self._on_legend_hovered(lane, trace))
        lane.legend.hide_requested.connect(lambda n=name: self._on_lane_toggle_requested(n, False))
        lane.legend.drag_moved.connect(lambda y, n=name: self._drag_lane(n, y))
        lane.legend.drag_dropped.connect(lambda y, n=name: self._drop_lane(n, y))
        lane.box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(lane.box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(lane.legend)
        row.addWidget(lane.widget, 1)
        if self.lanes:
            plot.setXLink(self.lanes["states"].plot)
        else:
            vb.sigXRangeChanged.connect(self._on_main_range_changed)
        self.lanes[name] = lane
        return lane

    def is_visible(self, name: str) -> bool:
        return self.lane_vis.get(name, name in DEFAULT_LANES)

    def set_visible(self, name: str, on: bool) -> bool:
        if self.is_visible(name) == on:
            return False
        self.lane_vis[name] = on
        self.settings.set_lane_visibility(self.lane_vis)
        self.layout_lanes()
        return True

    def ordered_lanes(self) -> List[str]:
        known = [n for n in self.lane_order if n in self.lanes]
        return known + [n for n in self.lanes if n not in known]

    def layout_lanes(self) -> None:
        names = self.ordered_lanes()
        visible = [n for n in names if self.is_visible(n)]
        saved = self.settings.lane_heights()
        total = self.splitter.height() if self.splitter.height() > 200 else 800
        fixed = {n: saved.get(n, STATES_DEFAULT_HEIGHT if n == "states" else None) for n in visible}
        free = [n for n in visible if fixed[n] is None]
        share = max(100, (total - sum(h for h in fixed.values() if h is not None)) // max(1, len(free)))
        sizes = []
        for i, n in enumerate(names):
            lane = self.lanes[n]
            self.splitter.insertWidget(i, lane.box)
            lane.box.setVisible(n in visible)
            self.splitter.setStretchFactor(i, 0 if n == "states" else 1)
            if n in visible:
                lane.plot.getAxis("bottom").setStyle(showValues=(n == visible[-1]))
            sizes.append((fixed[n] if fixed[n] is not None else share) if n in visible else 0)
        self.splitter.setSizes(sizes)
        self._fill_lane_bar()

    def _fill_lane_bar(self) -> None:
        lay = self._lane_bar_lay
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        hidden = [n for n in self.ordered_lanes() if not self.is_visible(n)]
        self.lane_bar.setVisible(bool(hidden))
        if not hidden:
            return
        label = QtWidgets.QLabel("Show lane")
        label.setProperty("tone", "muted")
        lay.addWidget(label)
        for n in hidden:
            chip = QtWidgets.QPushButton(f"+ {LANE_TITLES.get(n, (n.capitalize(), ''))[0]}")
            chip.setProperty("chip", "lane")
            chip.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, n=n: self._on_lane_toggle_requested(n, True))
            lay.addWidget(chip)
        lay.addStretch(1)

    def _save_lane_heights(self) -> None:
        sizes = dict(zip(self.ordered_lanes(), self.splitter.sizes()))
        self.settings.set_lane_heights({n: h for n, h in sizes.items() if h > 0})

    # ── Drag-to-reorder overlays ─────────────────────────────────────────
    @staticmethod
    def _overlay_window(w: QtWidgets.QWidget) -> QtWidgets.QWidget:
        w.setWindowFlags(
            QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.WindowTransparentForInput
        )
        w.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        return w

    def _drop_target(self, global_y: int) -> Tuple[Optional[str], int]:
        y = self.splitter.mapFromGlobal(QtCore.QPoint(0, global_y)).y()
        shown = [self.lanes[n].box for n in self.ordered_lanes() if self.is_visible(n)]
        for n in self.ordered_lanes():
            box = self.lanes[n].box
            if self.is_visible(n) and y < box.geometry().center().y():
                return n, box.geometry().top()
        return None, shown[-1].geometry().bottom() if shown else 0

    def _drag_lane(self, name: str, global_y: int) -> None:
        box = self.lanes[name].box
        origin = box.mapToGlobal(QtCore.QPoint(0, 0))
        if self._ghost is None:
            self._ghost = self._overlay_window(QtWidgets.QLabel())
            self._ghost.setPixmap(box.grab())
            self._ghost.setStyleSheet(f"border: 1px solid {theme.ACCENT};")
            self._ghost.resize(box.size())
            self._ghost.setWindowOpacity(0.75)
            self._dim = QtWidgets.QFrame(box)
            self._dim.setStyleSheet(
                f"background: {theme.qcolor(theme.SURFACE_0, 170).name(QtGui.QColor.NameFormat.HexArgb)};"
            )
            self._dim.setGeometry(box.rect())
            self._dim.show()
            self._dim.raise_()
            self._ghost_grab = global_y - origin.y()
        top_limit = self.splitter.mapToGlobal(QtCore.QPoint(0, 0)).y()
        bottom_limit = top_limit + self.splitter.height() - self._ghost.height()
        self._ghost.move(
            origin.x(),
            int(min(max(top_limit, global_y - self._ghost_grab), max(top_limit, bottom_limit))),
        )
        self._ghost.show()
        _before, line_y = self._drop_target(global_y)
        at = self.splitter.mapToGlobal(QtCore.QPoint(0, max(0, line_y - 1)))
        self.drop_line.setGeometry(at.x(), at.y(), self.splitter.width(), 3)
        self.drop_line.show()

    def _end_lane_drag(self) -> None:
        self.drop_line.hide()
        if self._ghost is not None:
            self._ghost.deleteLater()
            self._ghost = None
            self._dim.deleteLater()
            self._dim = None

    def _drop_lane(self, name: str, global_y: int) -> None:
        self._end_lane_drag()
        before, _ = self._drop_target(global_y)
        order = [n for n in self.ordered_lanes() if n != name]
        last_vis = max((i for i, n in enumerate(order) if self.is_visible(n)), default=-1)
        order.insert(order.index(before) if before in order else last_vis + 1, name)
        if order == self.ordered_lanes():
            return
        self.lane_order = order
        self.settings.set_lane_order(order)
        self.layout_lanes()

    # ── Per-recording Y-axis state & synchronized helpers ────────────────
    def is_y_manual(self, lane_name: str) -> bool:
        return lane_name in self._y_manual

    def zoom_y(self, lane_name: str, center: float, factor: float, fingerprint: str) -> None:
        plot = self.lanes[lane_name].plot
        lo, hi = plot.getViewBox().viewRange()[1]
        new = [center - (center - lo) * factor, center + (hi - center) * factor]
        plot.setYRange(*new, padding=0)
        self._y_manual[lane_name] = new
        self.settings.set_y_ranges(fingerprint, self._y_manual)

    def pan_y(self, lane_name: str, dy: float, *, final: bool, fingerprint: str) -> None:
        plot = self.lanes[lane_name].plot
        lo, hi = plot.getViewBox().viewRange()[1]
        plot.setYRange(lo + dy, hi + dy, padding=0)
        self._y_manual[lane_name] = [lo + dy, hi + dy]
        if final:
            self.settings.set_y_ranges(fingerprint, self._y_manual)

    def reset_y(self, lane_name: str, fingerprint: str) -> None:
        self._y_manual.pop(lane_name, None)
        self.settings.set_y_ranges(fingerprint, self._y_manual)
        self.auto_y(lane_name)

    def auto_y(self, lane_name: str) -> None:
        plot = self.lanes[lane_name].plot
        if lane_name == "spectrogram":
            plot.setYRange(0, 1000, padding=0)
        elif lane_name == "signal":
            rng = self._signal_y_range()
            if rng is not None:
                plot.setYRange(*rng, padding=0)
            else:
                plot.enableAutoRange(axis="y", enable=True)
        elif lane_name != "states":
            plot.enableAutoRange(axis="y", enable=True)

    def restore_y(self, fingerprint: str) -> None:
        saved = self.settings.y_ranges(fingerprint)
        for name, lane in self.lanes.items():
            if name in saved:
                lane.plot.setYRange(*saved[name], padding=0)
            else:
                self.auto_y(name)
        self._y_manual = dict(saved)

    def set_x_limits(self, duration: float) -> None:
        for lane in self.lanes.values():
            lane.plot.getViewBox().setLimits(xMin=0, xMax=duration, minXRange=0.05)

    def set_playhead(self, t: float) -> None:
        for lane in self.lanes.values():
            lane.playhead.setValue(t)

    def follow_playhead(self, t: float) -> None:
        """``set_playhead`` for every tick of the timer: skips the lanes on which nothing would visibly move."""
        for name, lane in self.lanes.items():
            if self.is_visible(name):
                follow_line(lane.playhead, lane.plot.getViewBox(), t)

    def set_region(self, region: Optional[Tuple[float, float]]) -> None:
        for lane in self.lanes.values():
            if region is None:
                lane.region.hide()
            else:
                lane.region.setRegion(region)
                lane.region.show()
