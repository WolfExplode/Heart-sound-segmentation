"""Workspace screen: one Recording, its Analysis and Annotation on stacked, linked lanes.

Coordinates four dedicated subsystems:
- ``LaneStack`` (``lane_stack.py``): linked plot splitter, drag-reordering, lane chips, Y ranges
- ``PlotRenderer`` (``plot_renderer.py``): trace catalog, PyQtGraph items, legends, BPM marks
- ``RecordingMedia`` (``media_loader.py``): token-guarded async audio, envelope, spectrogram
- ``CursorReadout`` / ``hover_text_for`` (``readout.py``): floating readouts and hover hit-testing
"""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pcg import analysis as A
from pcg import annotation as an
from pcg import audio as pcg_audio, batch, context, export, hrv_compare, stems
from pcg.clock import clock_text
from pcg.engine import EngineConfig
from pcg.engine.beat_timing import refine_beat_times
from pcg.present import Trace
from pcg.trend import PLATEAU

from . import theme
from .audio import SOURCE_FILTERED, SOURCE_STEMS, Player
from .chart import DEFAULT_BPM_RANGE, render_bpm_chart
from .export_dialog import ExportDialog
from .gain_editor import GainEditor
from .hrv_overlay import HRV_RMSSD, HRV_SDNN
from .issues_panel import IssuesPanel
from .items import PlotAxis, TimeAxis
from .lane_stack import (
    AXIS_WIDTH,
    DEFAULT_LANES,
    LANE_ORDER,
    LANE_TITLES,
    STATES_DEFAULT_HEIGHT,
    LaneStack,
)
from .lanes import Lane, OverviewViewBox, follow_line
from .media_loader import ORIGINAL_ENVELOPE, RecordingMedia
from .plot_renderer import (
    ANN_BPM,
    ANN_BPM_INSTANT,
    BPM_PEAK,
    BPM_TRACE,
    BPM_TREND,
    PSEUDO_TRACES,
    PlotRenderer,
    legend_label,
)
from .range_edit import PendingRangeEdit, SelectionChanged
from .readout import (
    HOVER_PX,
    PEAKS_NOISE,
    PEAKS_S1,
    PEAKS_S2,
    ROW_ALG,
    ROW_ANN,
    ROW_BEFORE,
    ROW_DEF,
    ROW_DIS,
    CursorReadout,
    hover_text_for,
)
from .recording_panel import RecordingPanel
from .recovery_editor import RecoveryEditor
from .trend_editor import KEYS as TREND_KEYS, TrendEditor
from .state import AnalyzeWorker, AnnotationDoc, Settings, downloads_dir, reveal_in_folder
from .stem_mixer import StemMixer
from .summary import summary_html
from .theme import qcolor
from .video_window import VideoWindow
from .widgets import LEGEND_WIDTH, KeyButton, StageChip

__all__ = [
    "ANN_BPM",
    "ANN_BPM_INSTANT",
    "AXIS_WIDTH",
    "BPM_TRACE",
    "DEFAULT_LANES",
    "HOVER_PX",
    "LANE_ORDER",
    "LANE_TITLES",
    "ORIGINAL_ENVELOPE",
    "PEAKS_NOISE",
    "PEAKS_S1",
    "PEAKS_S2",
    "PSEUDO_TRACES",
    "ROW_ALG",
    "ROW_ANN",
    "ROW_BEFORE",
    "ROW_DEF",
    "ROW_DIS",
    "STATES_DEFAULT_HEIGHT",
    "Workspace",
    "downloads_dir",
    "legend_label",
]

PAINT_KEYS = {QtCore.Qt.Key.Key_N: an.NOISY, QtCore.Qt.Key.Key_M: an.NO_HEARTBEAT}
# Event types Workspace.eventFilter acts on; it sees every event in the app, so all others return at once.
_FILTERED_EVENTS = frozenset({
    QtCore.QEvent.Type.ShortcutOverride,
    QtCore.QEvent.Type.MouseButtonPress,
    QtCore.QEvent.Type.MouseButtonRelease,
    QtCore.QEvent.Type.MouseMove,
    QtCore.QEvent.Type.Leave,
    QtCore.QEvent.Type.KeyPress,
    QtCore.QEvent.Type.KeyRelease,
    QtCore.QEvent.Type.ApplicationDeactivate,
    QtCore.QEvent.Type.Hide,
})


def _prompt_range_rerun(parent: QtWidgets.QWidget, a: float, b: float) -> bool:
    """Ask the user to confirm before re-labeling ``[a, b]``."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Re-label selection")
    layout = QtWidgets.QVBoxLayout(dialog)
    layout.addWidget(QtWidgets.QLabel(
        f"Re-detect sounds at {clock_text(a)}–{clock_text(b)}.\n"
        "Includes 15 seconds of surrounding audio on each side.\n"
        "Replaces Annotation labels only inside the selection.\n"
        "Undo with Ctrl+Z; save with Ctrl+S."
    ))
    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
    )
    buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Run and re-label")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted


def _calculate_hrv(spans, beats, signal, params, cuts):
    """HRV figures of an Annotation's *spans*, or none for the *beats* of an Analysis, and the curves drawn over the
    heart rate."""
    figures = {}
    if spans is not None:
        times, trusted, error = beats = export.annotation_beats(spans, signal, cuts)
        figures = export.hrv_figures(beats, params, cuts)
    else:
        (times, trusted), error = beats, None
        if signal is not None:
            times, error = refine_beat_times(signal.samples, signal.sample_rate, times, cuts)
    if error is None:
        error = np.full(len(times), np.inf)
    drawn = hrv_compare.curves(
        hrv_compare.sliding(times, trusted, error, EngineConfig.from_dict(params).metrics, cuts), cuts)
    return figures, {HRV_RMSSD: drawn["rmssd"], HRV_SDNN: drawn["sdnn"]}


def _read_hrv_signal(key: Tuple[str, str]):
    """The audio of a (path, channel) that Annotation beats are timed on, or None if it cannot be read."""
    try:
        return pcg_audio.engine_signals(*key)[0][1]
    except Exception:
        logging.warning("Could not read %s to time the Annotation's beats", key[0], exc_info=True)
        return None


class Workspace(QtWidgets.QWidget):
    title_changed = QtCore.Signal(str)
    analyses_changed = QtCore.Signal()
    _fingerprint_ready = QtCore.Signal(int, str, str)  # open token, fingerprint, error
    _stems_exported = QtCore.Signal(object, bool, str)  # paths, whether to show them, error
    _label_hrv_ready = QtCore.Signal(object, object, object)  # job, AudioSignal, result of _calculate_hrv

    def __init__(self, settings: Settings, library: A.Library, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.library = library
        self.path: Optional[str] = None
        self.fingerprint = ""
        self.analysis: Optional[A.Analysis] = None
        self.doc: Optional[AnnotationDoc] = None
        self.algo_spans: an.Spans = ()
        self.disagreements: List[an.Disagreement] = []
        self.selected: Optional[an.Span] = None
        self.region: Optional[Tuple[float, float]] = None
        self.paint_kind: Optional[str] = None
        self.player = Player()

        self.worker = AnalyzeWorker(self)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.range_worker = AnalyzeWorker(self)
        self.range_worker.progress.connect(self._on_worker_progress)
        self.range_worker.range_finished.connect(self._on_range_finished)
        self._range_target: PendingRangeEdit | None = None
        self._open_token = 0
        self._pending_analysis_path: Optional[str] = None
        self._identifying = False  # first open: the fingerprint is still being computed
        self._rerun_after_open = False
        self._fingerprint_ready.connect(self._on_fingerprint_ready)

        self.media = RecordingMedia(self)
        self.media.audio_ready.connect(self._on_audio_ready)
        self.media.filtered_ready.connect(self._on_filtered_ready)
        self.media.envelope_ready.connect(self._apply_original_envelope)
        self.media.audio_failed.connect(self._on_audio_failed)
        self.media.envelope_failed.connect(self._on_original_envelope_failed)
        self.media.spectrogram_ready.connect(self._on_spectrogram_ready)

        self._syncing = False
        self._build_ui()
        self._build_shortcuts()
        self._timer = QtCore.QTimer(self, interval=33, timeout=self._tick)
        self._timer.start()
        self._hrv_audio = (None, None)  # (recording and channel, their AudioSignal)
        self._label_hrv = (None, {})  # (recording and channel, latest HRV figures from the labels)
        self._hrv_curves = (None, {})  # (whose beats, the curves drawn over the heart rate)
        self._hrv_job = None  # the calculation whose result is wanted
        self._hrv_running = False
        self._label_hrv_ready.connect(self._on_label_hrv)
        self._stems_exported.connect(self._on_stems_exported)
        self._issues_timer = QtCore.QTimer(self, singleShot=True, interval=150, timeout=self._refresh_issues)
        self._bpm_held = False
        self._bpm_readout = CursorReadout(self.lanes["bpm"].widget.viewport())
        QtWidgets.QApplication.instance().installEventFilter(self)

    # ── Compatibility properties delegating to subsystems ────────────────
    @property
    def _audio_token(self) -> int:
        return self.media.audio_token

    @_audio_token.setter
    def _audio_token(self, value: int) -> None:
        self.media.audio_token = value

    @property
    def _original_envelope(self) -> Optional[Trace]:
        return self.media.original_envelope

    @_original_envelope.setter
    def _original_envelope(self, value: Optional[Trace]) -> None:
        self.media.original_envelope = value

    @property
    def _ann_bpm(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return self.renderer.ann_bpm

    @_ann_bpm.setter
    def _ann_bpm(self, value: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        self.renderer.ann_bpm = value

    # ─────────────────────────────────────────────────────────────────────
    # UI construction
    # ─────────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        header = QtWidgets.QFrame()
        header.setObjectName("header")
        header_layout = QtWidgets.QVBoxLayout(header)
        header_layout.setContentsMargins(0, 4, 0, 0)
        header_layout.setSpacing(0)

        top = QtWidgets.QHBoxLayout()
        header_layout.addLayout(top)
        top.setContentsMargins(12, 6, 10, 6)
        top.setSpacing(8)
        self.name_label = QtWidgets.QLabel("No recording")
        self.name_label.setObjectName("title")
        self.name_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.algo_badge = theme.badge("", "info")
        self.algo_badge.hide()
        self.info_label = QtWidgets.QLabel()
        self.info_label.setFont(theme.mono_font(8.5))
        self.info_label.setProperty("tone", "secondary")
        self.gate_badge = theme.badge("Gate failed", "warning")
        self.gate_badge.hide()
        self.stale_badge = theme.badge("Stale", "warning")
        self.stale_badge.hide()
        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setProperty("tone", "accent")
        self.rerun_btn = KeyButton("Re-run", "Ctrl R", clicked=self.rerun)
        self.range_btn = KeyButton("Re-label selection…", "Ctrl Shift R", clicked=self.rerun_selection)
        self.range_btn.setToolTip("Re-detect the selected audio and update its Annotation")
        self.cancel_btn = QtWidgets.QPushButton("Cancel", clicked=self.cancel_analysis)
        self.cancel_btn.hide()
        self.flip_btn = KeyButton("Flip S1/S2 after playhead", clicked=self.flip_at_playhead)
        self.flip_btn.setToolTip("Ctrl+click to flip S1/S2 before the playhead.")
        self.source_btn = KeyButton("", "T", clicked=self.toggle_source)
        self.source_btn.setToolTip("Switch between the original audio, the band-passed audio and, once made, the stems")
        self._show_source("Audio loading…", enabled=False)
        for w in (self.name_label, self.algo_badge, self.info_label, self.gate_badge, self.stale_badge):
            top.addWidget(w)
        top.addStretch(1)
        for w in (self.progress_label, self.cancel_btn, self.rerun_btn, self.range_btn, self.flip_btn, self.source_btn):
            top.addWidget(w)

        # Lane stack and plot renderer
        self.lane_stack = LaneStack(
            self,
            self.settings,
            on_mouse_moved=self._on_mouse_moved,
            on_legend_toggled=self._on_legend_toggled,
            on_legend_hovered=PlotRenderer.highlight,
            on_lane_toggle_requested=self.set_lane_visible,
            on_main_range_changed=self._main_range_changed,
            on_bpm_range_changed=self._bpm_range_changed,
            signal_y_range=self._signal_y_range,
        )
        self.lanes: Dict[str, Lane] = self.lane_stack.lanes
        self.lane_split = self.lane_stack.splitter
        self.lane_bar = self.lane_stack.lane_bar
        self.lane_vis = self.lane_stack.lane_vis
        self.lane_order = self.lane_stack.lane_order

        self.renderer = PlotRenderer(self.lane_stack, self.settings)
        self.trace_vis = self.renderer.trace_vis
        self.stages_on = self.renderer.stages_on

        # Second header row: debug stage chips (left) and side panel toggles (right)
        sub = QtWidgets.QFrame()
        sub.setObjectName("header")
        chips = QtWidgets.QHBoxLayout(sub)
        chips.setContentsMargins(12, 4, 10, 4)
        chips.setSpacing(6)
        debug = QtWidgets.QLabel("Debug stages")
        debug.setProperty("tone", "muted")
        chips.addWidget(debug)
        self.stage_chips: Dict[str, StageChip] = {}
        for stage in theme.DEBUG_STAGES:
            self._add_stage_chip(stage, chips)
        self._chip_row = chips
        chips.addStretch(1)
        self.video_btn = QtWidgets.QPushButton("Video", checkable=True)
        self.video_btn.clicked.connect(self._toggle_video)
        self.issues_btn = QtWidgets.QPushButton("Issues", checkable=True)
        self.summary_btn = QtWidgets.QPushButton("Summary", checkable=True)
        self.recording_btn = QtWidgets.QPushButton("Recording", checkable=True)
        self.issues_btn.clicked.connect(lambda on: self._show_side("issues" if on else ""))
        self.summary_btn.clicked.connect(lambda on: self._show_side("summary" if on else ""))
        self.recording_btn.clicked.connect(lambda on: self._show_side("recording" if on else ""))
        self.stem_mixer = StemMixer(self)
        for w in (self.stem_mixer.button, self.video_btn, self.issues_btn, self.summary_btn, self.recording_btn):
            chips.addWidget(w)

        # Overview strip
        self.overview = pg.PlotItem(
            viewBox=OverviewViewBox(self), axisItems={"left": PlotAxis("left"), "bottom": TimeAxis("bottom")})
        self.overview.setMouseEnabled(x=False, y=False)
        self.overview.setMenuEnabled(False)
        self.overview.hideButtons()
        self.overview.getAxis("left").setWidth(AXIS_WIDTH)
        self.overview.getAxis("left").setStyle(showValues=False)
        for ax in ("left", "bottom"):
            theme.style_axis(self.overview.getAxis(ax))
        self.overview_widget = pg.PlotWidget(plotItem=self.overview)
        self.overview_widget.setFixedHeight(64)
        self.overview_region = pg.LinearRegionItem(
            brush=qcolor(theme.ACCENT, 34), pen=qcolor(theme.ACCENT, 150), movable=False
        )
        self.overview_curve = pg.PlotDataItem(
            pen=pg.mkPen(theme.ENVELOPE), fillLevel=0, brush=qcolor(theme.ENVELOPE_FILL)
        )
        self.overview_playhead = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.PLAYHEAD, width=1))
        for it in (self.overview_curve, self.overview_region, self.overview_playhead):
            self.overview.addItem(it)
        overview_row = QtWidgets.QWidget()
        orow = QtWidgets.QHBoxLayout(overview_row)
        orow.setContentsMargins(0, 0, 0, 0)
        orow.setSpacing(0)
        ov_label = QtWidgets.QLabel("Overview")
        ov_label.setObjectName("overviewLegend")
        ov_label.setProperty("tone", "muted")
        ov_label.setFixedWidth(LEGEND_WIDTH)
        ov_label.setContentsMargins(10, 0, 0, 0)
        orow.addWidget(ov_label)
        orow.addWidget(self.overview_widget, 1)

        # Editors & annotation status strip
        self.gain_editor = GainEditor(self)
        self.recovery_editor = RecoveryEditor(self)
        self.trend_editor = TrendEditor(self)
        self.gain_editor.row.insertWidget(1, self.recovery_editor.add_btn)
        gain_row = QtWidgets.QHBoxLayout()
        gain_row.setContentsMargins(12, 0, 10, 0)
        self.annotation_badge = theme.badge()
        self.annotation_dirty = theme.badge("Unsaved changes", "warning")
        self.annotation_detail = QtWidgets.QLabel()
        self.annotation_detail.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.annotation_detail.setProperty("tone", "secondary")
        self.annotation_detail.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        self.open_labels_btn = QtWidgets.QPushButton("Open labels…", clicked=self.open_annotation_file)
        self.open_labels_btn.setToolTip("Open an Annotation (.annotation.json) for this recording")
        self.save_labels_btn = KeyButton("Save labels", "Ctrl S", clicked=self.save_annotation)
        gain_row.setSpacing(8)
        for w in (self.annotation_badge, self.annotation_dirty, self.open_labels_btn, self.save_labels_btn):
            gain_row.addWidget(w)
        gain_row.addWidget(self.annotation_detail, 1)
        self._update_annotation_status()
        gain_row.addWidget(self.gain_editor)
        header_layout.insertLayout(0, gain_row)

        # Side panels & video window
        self.issues_panel = IssuesPanel()
        self.issues_panel.jump_requested.connect(self._jump_to_issue)
        self.issues_panel.count_changed.connect(
            lambda n: self.issues_btn.setText(f"Issues  {n}" if n else "Issues")
        )
        self.summary_text = QtWidgets.QTextBrowser()
        self.summary_text.setOpenLinks(False)
        self.side = QtWidgets.QFrame()
        self.side.setObjectName("sidePanel")
        self.side_stack = QtWidgets.QStackedLayout(self.side)
        self.side_stack.addWidget(self.issues_panel)
        self.side_stack.addWidget(self.summary_text)
        self.recording_panel = RecordingPanel(self)
        self.side_stack.addWidget(self.recording_panel)
        self.video_window = VideoWindow(self.player, self)
        self.video_window.finished.connect(self._video_closed)

        # Main splitter
        split = QtWidgets.QSplitter()
        split.setHandleWidth(1)
        self.lanes_box = lanes_box = QtWidgets.QWidget()
        lb = QtWidgets.QVBoxLayout(lanes_box)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.setSpacing(0)
        lb.addWidget(overview_row)
        lb.addWidget(self.lane_split, 1)
        lb.addWidget(self.lane_bar)
        split.addWidget(lanes_box)
        split.addWidget(self.side)
        split.setStretchFactor(0, 1)
        split.setSizes([1500, 340])

        self.status = QtWidgets.QLabel()
        self.status.setFont(theme.mono_font(8.5))
        self.status.setProperty("tone", "secondary")
        self.status.setContentsMargins(12, 3, 12, 3)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(header)
        lay.addWidget(sub)
        lay.addWidget(self.stem_mixer)
        lay.addWidget(split, 1)
        lay.addWidget(self.status)
        self._show_side(self.settings.get_json("side_panel", ""))
        self.lane_stack.layout_lanes()

    def _add_stage_chip(self, stage: str, row: QtWidgets.QHBoxLayout, index: int = -1) -> None:
        chip = StageChip(stage)
        chip.setChecked(bool(self.stages_on.get(stage)))
        chip.toggled.connect(lambda on, s=stage: self.set_stage(s, on))
        self.stage_chips[stage] = chip
        if index < 0:
            row.addWidget(chip)
        else:
            row.insertWidget(index, chip)

    def _show_side(self, which: str) -> None:
        panels = {"issues": 0, "summary": 1, "recording": 2}
        if which not in panels:
            which = ""
        self.side.setVisible(bool(which))
        if which:
            self.side_stack.setCurrentIndex(panels[which])
        self.issues_btn.setChecked(which == "issues")
        self.summary_btn.setChecked(which == "summary")
        self.recording_btn.setChecked(which == "recording")
        self.settings.set_json("side_panel", which)

    def _toggle_video(self, on: bool) -> None:
        if on:
            self.video_window.set_recording(self.path)
            self.video_window.show()
        else:
            self.video_window.close()

    def _video_closed(self) -> None:
        self.video_btn.setChecked(False)
        self.video_window.set_recording(None)

    def _build_shortcuts(self) -> None:
        def sc(key, fn):
            s = QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=fn)
            s.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)

        sc("Space", self.player_toggle)
        sc("T", self.toggle_source)
        sc("1", lambda: self.place(an.S1))
        sc("2", lambda: self.place(an.S2))
        sc("X", self.delete_span)
        sc("Delete", self.delete_selection)
        sc("Backspace", self.delete_point)
        sc("Escape", self.cancel_point_add)
        sc("F", self.relabel_span)
        sc("C", self.toggle_cut)
        sc("A", self.replace_region_from_algorithm)
        sc("]", lambda: self.step_issue(+1))
        sc("[", lambda: self.step_issue(-1))
        sc("G", lambda: self.set_lane_visible("spectrogram", not self.lane_stack.is_visible("spectrogram")))
        sc("Ctrl+Z", self.undo)
        sc("Ctrl+Shift+Z", self.redo)
        sc("Ctrl+Y", self.redo)
        sc("Ctrl+S", self.save_annotation)
        sc("Ctrl+R", self.rerun)
        sc("Ctrl+Shift+R", self.rerun_selection)
        sc("Ctrl+Shift+C", self.copy_context)
        sc("Ctrl+Shift+E", self.export_dialog)

    # ─────────────────────────────────────────────────────────────────────
    # Global event filter & BPM cursor readout
    # ─────────────────────────────────────────────────────────────────────
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t not in _FILTERED_EVENTS:
            return False
        focus = QtWidgets.QApplication.focusWidget()
        editing_metadata = focus is not None and self.recording_panel.isAncestorOf(focus)
        if editing_metadata and t == QtCore.QEvent.Type.ShortcutOverride:
            ev.accept()
            return True
        viewport = self.lanes["bpm"].widget.viewport()
        if t == QtCore.QEvent.Type.MouseButtonRelease and ev.button() == QtCore.Qt.MouseButton.RightButton:
            held, self._bpm_held = self._bpm_held, False
            self._bpm_readout.hide()
            if held and obj is viewport:
                return True
        elif obj is viewport:
            if t == QtCore.QEvent.Type.MouseButtonPress and ev.button() == QtCore.Qt.MouseButton.RightButton:
                self.recovery_editor.hover_label.hide()
                if self._show_bpm_readout(ev.position().toPoint()):
                    self._bpm_held = True
                    return True
            elif t == QtCore.QEvent.Type.MouseMove and self._bpm_held:
                if ev.buttons() & QtCore.Qt.MouseButton.RightButton:
                    self._show_bpm_readout(ev.position().toPoint())
                else:
                    self._bpm_held = False
                    self._bpm_readout.hide()
                return True
            elif t == QtCore.QEvent.Type.Leave:
                self._bpm_readout.hide()
                self.recovery_editor.hover_label.hide()
        if t in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease) and ev.key() in PAINT_KEYS:
            if not ev.isAutoRepeat():
                kind = PAINT_KEYS[ev.key()]
                if t == QtCore.QEvent.Type.KeyRelease:
                    if self.paint_kind == kind:
                        self.paint_kind = None
                elif self.isVisible() and not editing_metadata:
                    self.paint_kind = kind
        elif t in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease) and ev.key() in TREND_KEYS:
            return self.trend_editor.key_event(
                ev, pressed=t == QtCore.QEvent.Type.KeyPress, enabled=self.isVisible() and not editing_metadata)
        elif t == QtCore.QEvent.Type.ApplicationDeactivate or (t == QtCore.QEvent.Type.Hide and obj in (self, viewport)):
            self.paint_kind = self.trend_editor.held = None
            self.recovery_editor.hover_label.hide()
            self._bpm_held = False
            self._bpm_readout.hide()
        return False

    def _show_bpm_readout(self, pos: QtCore.QPoint) -> bool:
        lane = self.lanes["bpm"]
        scene_pos = lane.widget.mapToScene(pos)
        vb = lane.plot.getViewBox()
        if self.analysis is None or not vb.sceneBoundingRect().contains(scene_pos):
            self._bpm_readout.hide()
            return False
        at = vb.mapSceneToView(scene_pos)
        QtWidgets.QToolTip.hideText()
        distance = self.renderer.peak_distance_text(at.x())
        lines = [f"{at.y():.4g} BPM", distance, self.renderer.hrv.text_at(at.x())]
        self._bpm_readout.show_at(pos, "\n".join(line for line in lines if line))
        return True

    # ─────────────────────────────────────────────────────────────────────
    # Opening & media lifecycle
    # ─────────────────────────────────────────────────────────────────────
    def maybe_close(self) -> bool:
        """Ask about unsaved Annotation changes. False = the user cancelled."""
        if self.doc is None or not self.doc.dirty:
            return True
        r = QtWidgets.QMessageBox.question(
            self, "Unsaved Annotation", "Save the Annotation changes first?",
            QtWidgets.QMessageBox.StandardButton.Save | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if r == QtWidgets.QMessageBox.StandardButton.Cancel:
            return False
        if r == QtWidgets.QMessageBox.StandardButton.Save:
            return self.save_annotation()
        return True

    def open_recording(self, path: str, analysis_path: Optional[str] = None) -> None:
        self.player.clear()
        self.media.clear()
        self._issues_timer.stop()
        self.issues_panel.set_issues([], [])
        self.summary_text.clear()
        self._hrv_job = None
        self.info_label.clear()
        self.algo_badge.hide()
        self.gate_badge.hide()
        self.stale_badge.hide()
        self.algo_spans = ()
        self.disagreements = []
        self.gain_editor.clear_recording()
        self.stem_mixer.clear_recording()
        self.worker.cancel()
        self._range_target = None
        self.range_worker.cancel()
        self.path = str(Path(path).resolve())
        if self.video_btn.isChecked():
            self.video_window.set_recording(self.path)
        self._open_token += 1
        token = self._open_token
        self._identifying = False
        self._rerun_after_open = False
        self.fingerprint = ""
        self.analysis = None
        self.renderer.clear_catalog()
        self.doc = None
        self.selected = None
        self.region = None
        self.name_label.setText(Path(self.path).name)
        try:
            cached = self.library.fingerprints.lookup(self.path)
        except OSError:
            cached = None  # let the full read below report the problem
        if cached is not None:
            self._finish_open(cached, analysis_path)
            return
        # First open: hashing decodes the whole recording (seconds for hour-long files), so it
        # runs off the UI thread and the rest of the open continues in _on_fingerprint_ready.
        self._pending_analysis_path = analysis_path
        self._identifying = True
        self.trend_editor.load_recording()
        self.recovery_editor.load_recording()  # blank the previous recording's markers and metadata
        self.recording_panel.load_recording()
        self._clear_plots()
        self._emit_title()
        self.status.setText("Identifying recording (first open)…")
        rec = self.path

        def work() -> None:
            try:
                result = (self.library.fingerprints.get(rec), "")
            except Exception as exc:  # noqa: BLE001
                result = ("", str(exc) or type(exc).__name__)
            try:
                self._fingerprint_ready.emit(token, *result)
            except RuntimeError:
                pass  # the workspace was closed while hashing

        threading.Thread(target=work, daemon=True).start()

    def _is_open(self, path: str) -> bool:
        return bool(self.path) and Path(path).resolve() == Path(self.path).resolve()

    def release_recording(self, path: str) -> None:
        """Close the video of *path* if it is shown: Windows cannot rename a file that is open."""
        if self._is_open(path):
            self.video_window.set_recording(None)

    def recording_renamed(self, old: str, new: str) -> None:
        """Follow the open recording to its new name, or reopen its video if the rename failed (*old* == *new*)."""
        if not self._is_open(old):
            return
        before, self.path = self.path, str(Path(new).resolve())
        if self.video_btn.isChecked():
            self.video_window.set_recording(self.path)
        if self.path == before:
            return
        for labels, moved in an.renamed_sidecars(before, self.path):
            if self.doc is not None and self.doc.path == labels and not labels.exists():
                self.doc.path = moved
        if self._range_target is not None:
            self._range_target = replace(self._range_target, path=self.path)
        for name in ("_hrv_audio", "_label_hrv"):  # both are (key, value), with the path first in the key
            key, value = getattr(self, name)
            if key and key[0] == before:
                setattr(self, name, ((self.path, *key[1:]), value))
        self.name_label.setText(Path(self.path).name)
        self._update_annotation_status()
        self._emit_title()
        if self.analysis is not None:
            self._update_header()

    def _on_fingerprint_ready(self, token: int, fingerprint: str, error: str) -> None:
        if token != self._open_token:
            return  # another recording was opened meanwhile
        self._identifying = False
        self.status.setText("")
        if error:
            self._rerun_after_open = False
            self.status.setText(f"Could not read recording: {error}")
            QtWidgets.QMessageBox.critical(self, "Could not open recording", f"{Path(self.path).name}\n\n{error}")
            return
        self._finish_open(fingerprint, self._pending_analysis_path)

    def _finish_open(self, fingerprint: str, analysis_path: Optional[str]) -> None:
        self.fingerprint = fingerprint
        self.trend_editor.load_recording()
        self.recovery_editor.load_recording()
        self.recording_panel.load_recording()
        self._update_annotation_status()
        self._emit_title()
        found = analysis_path or self.library.latest(self.fingerprint)
        if found:
            self._load_analysis(str(found), keep_view=False)
        else:
            self._clear_plots()
            self.rerun()
        if self._rerun_after_open:
            self._rerun_after_open = False
            self.rerun()  # requested while identifying: now uses the saved Analysis's settings
        self._load_audio()

    def _load_analysis(self, analysis_path: str, keep_view: bool) -> None:
        view = self.lanes["states"].plot.getViewBox().viewRange()[0] if keep_view else None
        self.analysis = self.library.open(analysis_path)
        self.algo_spans = an.from_states(
            self.analysis.states.start, self.analysis.states.end, self.analysis.states.state,
            sources=self.analysis.states.source,
        )
        if self.doc is None:
            self._open_annotation_for_recording()
        else:
            self.doc.reseed(self.algo_spans)
        self._rebuild_plots()
        dur = self.analysis.duration_sec
        self.lane_stack.set_x_limits(dur)
        self.overview.setXRange(0, dur, padding=0)
        if view is None:
            view = (0.0, min(dur, 30.0))
        self.lanes["states"].plot.setXRange(*view, padding=0)
        self._update_header()
        self._on_doc_changed()

    def _load_audio(self) -> None:
        channel = self.analysis.channel if self.analysis else pcg_audio.CHANNEL_MIXED
        params = dict(self.analysis.params) if self.analysis else A.current_config_params()
        self._show_source("Audio: loading…", enabled=False)
        self.media.load_recording(self.path, channel, params)

    def _on_audio_ready(self, sig, sr: int, _params) -> None:
        self.player.set_audio(sig, sr)
        if self.lane_stack.is_visible("spectrogram"):
            self._request_spectrogram()
        self._show_source("Original audio  (filtered loading…)")
        self.stem_mixer.refresh()

    def _on_filtered_ready(self, filt) -> None:
        self.player.set_filtered(filt)
        self._show_source(self._source_text())

    def _original_envelope_ready(self, token: int, payload) -> None:
        trace = self.media.accept_envelope(token, payload)
        if trace is not None:
            self._apply_original_envelope(trace)

    def _apply_original_envelope(self, trace: Trace) -> None:
        self.renderer.ensure_original_envelope_meta(trace)
        self._show(ORIGINAL_ENVELOPE, self._wanted(ORIGINAL_ENVELOPE))
        self.renderer.fill_legends()
        if not self.lane_stack.is_y_manual("signal"):
            self.lane_stack.auto_y("signal")

    def _on_original_envelope_failed(self, message: str) -> None:
        self.status.setText(f"Original audio envelope unavailable: {message}")

    def _on_audio_failed(self, message: str) -> None:
        self._show_source("Audio: unavailable", enabled=False)
        self.status.setText(f"Could not load audio: {message}")

    def _request_spectrogram(self) -> None:
        src = self.player.samples()
        if src is None:
            return
        self.status.setText("Computing spectrogram…")
        self.media.request_spectrogram(src, self.player.sample_rate)

    def _on_spectrogram_ready(self, spec) -> None:
        self.status.setText("")
        self.renderer.draw_spectrogram(spec)

    def _drop_spectrogram(self) -> None:
        self.media.drop_spectrogram()
        self.renderer.draw_spectrogram(None)
        if self.status.text().startswith("Computing spectrogram"):
            self.status.setText("")

    # ─────────────────────────────────────────────────────────────────────
    # Plots & lanes orchestration
    # ─────────────────────────────────────────────────────────────────────
    def _clear_plots(self) -> None:
        self.renderer.clear_plots(self.overview_curve)
        self.recovery_editor.draw()

    def _wanted(self, name: str) -> bool:
        return self.renderer.wanted(name)

    def _rebuild_plots(self) -> None:
        self._clear_plots()
        self.renderer.build_catalog(self.analysis)
        self._sync_stage_chips()
        self.lane_stack.layout_lanes()
        for name in self.renderer.metas:
            self._show(name, self._wanted(name))
        if self.lane_stack.is_visible("spectrogram"):
            self.renderer.draw_spectrogram(self.media.spec)
        self.renderer.draw_states(self.analysis)
        self.renderer.draw_overview(self.analysis, self.overview, self.overview_curve)
        self.renderer.fill_legends()
        self.lane_stack.restore_y(self.fingerprint)
        self._update_bpm_extremes()
        self._update_trend()

    def _sync_stage_chips(self) -> None:
        extra = [
            g for g in theme.stage_order(m.group for m in self.renderer.metas.values())
            if g not in self.stage_chips and g not in theme.ALWAYS_LISTED
        ]
        for stage in extra:
            index = self._chip_row.indexOf(self.stage_chips[theme.DEBUG_STAGES[-1]]) + 1
            self._add_stage_chip(stage, self._chip_row, index)

    def set_stage(self, stage: str, on: bool) -> None:
        self.stages_on[stage] = on
        self.settings.set_stages(self.stages_on)
        if self.analysis is None:
            return
        for name, m in self.renderer.metas.items():
            if m.group == stage:
                self._show(name, self._wanted(name))
        self.renderer.fill_legends()

    def _show(self, name: str, shown: bool) -> None:
        if name == ORIGINAL_ENVELOPE:
            if self.media.original_envelope is not None:
                self.renderer.set_trace_shown(self.media.original_envelope, shown)
        elif name in (PEAKS_S1, PEAKS_S2, PEAKS_NOISE):
            self.renderer.set_peaks_shown(self.analysis, name, shown)
        elif name in (ANN_BPM, ANN_BPM_INSTANT):
            self.renderer.set_ann_bpm_shown(name, shown)
        elif name in (HRV_RMSSD, HRV_SDNN):
            self.renderer.hrv.show(name, self.renderer.styles[name], shown)
        elif name in (BPM_TREND, BPM_PEAK):
            pass  # drawn below, from whichever curve is shown
        else:
            t = self.analysis.trace(name)
            if t is not None:
                self.renderer.set_trace_shown(t, shown)
        if name in (BPM_TRACE, ANN_BPM):
            self._update_bpm_extremes()
        if name in (BPM_TRACE, ANN_BPM, BPM_TREND, BPM_PEAK):
            self._update_trend()

    def _bpm_extreme_source(self) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
        return self.renderer.bpm_extreme_source(self.analysis)

    def _recovery_source(self) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
        """The curve recovery and trend are measured on: uncertain stretches count, or a brief one would end the recovery."""
        src = self._bpm_extreme_source()
        uncertain = export.uncertain_bpm_series(self.analysis) if src is not None and not src[3] else None
        if uncertain is None:
            return src
        return (src[0], np.where(np.isfinite(src[1]), src[1], uncertain[1]), *src[2:])

    def _update_trend(self) -> None:
        def source(name):
            shown = self.analysis is not None and name in self.renderer.metas and self._wanted(name)
            return self._recovery_source() if shown else None

        marks = self.recording_panel.trend_marks()
        for name, draw in ((BPM_TREND, self.renderer.draw_trend), (BPM_PEAK, self.renderer.draw_peak)):
            src = source(name)
            from_labels = src is not None and src[3]
            cuts = () if src is None else self.doc.cuts if from_labels else self.analysis.cuts
            draw(src, marks, cuts)

    def show_trace(self, name: str) -> None:
        """Redraw a trace, turning it on in the legend if it was off."""
        if name in self.renderer.metas and not self._wanted(name):
            self._on_legend_toggled(name, True)
            self.renderer.fill_legends()
        else:
            self._show(name, True)

    def _update_bpm_extremes(self) -> None:
        if self.analysis is None:
            return
        self.recovery_editor.draw()
        self.renderer.update_bpm_extremes(self.analysis, on_jump=lambda at: self.center_on(at, at))

    def _bpm_range_changed(self) -> None:
        """Panning and zooming move what is drawn by themselves; only labels at the edges need turning."""
        self.recovery_editor.hover_label.hide()
        self.renderer.anchor_bpm_labels()

    def _draw_annotation(self) -> None:
        spans = self.doc.spans if self.doc else ()
        self.renderer.draw_annotation(spans, self.disagreements, self.selected)

    def _envelope_trace(self) -> Optional[Trace]:
        return self.renderer.envelope_trace(self.analysis)

    def _signal_y_range(self) -> Optional[Tuple[float, float]]:
        gain_active = self.gain_editor.add_btn.isChecked() or bool(self.gain_editor.edits)
        return self.renderer.signal_y_range(self.analysis, self.media.original_envelope, gain_active=gain_active)

    def _on_legend_toggled(self, name: str, on: bool) -> None:
        self.trace_vis[name] = on
        self.settings.set_trace_visibility(self.trace_vis)
        self._show(name, on)
        if on and name in (HRV_RMSSD, HRV_SDNN):
            self._refresh_summary()  # it may not have been calculated
        if name == ORIGINAL_ENVELOPE and not self.lane_stack.is_y_manual("signal"):
            self.lane_stack.auto_y("signal")

    def set_lane_visible(self, name: str, on: bool) -> None:
        if not self.lane_stack.set_visible(name, on):
            return
        if name == "spectrogram" and not on:
            self._drop_spectrogram()
        if self.analysis is not None and on:
            self._realize_lane(name)
        elif on and name == "signal" and self.media.original_envelope is not None:
            self._show(ORIGINAL_ENVELOPE, self._wanted(ORIGINAL_ENVELOPE))
            if not self.lane_stack.is_y_manual(name):
                self.lane_stack.auto_y(name)

    def _realize_lane(self, lane_name: str) -> None:
        for name, m in self.renderer.metas.items():
            if m.lane == lane_name:
                self._show(name, self._wanted(name))
        if lane_name == "states":
            self.renderer.draw_states(self.analysis)
        if lane_name in ("bpm", "states"):
            self._on_doc_changed()
        if lane_name == "spectrogram":
            if self.media.spec is None:
                self._request_spectrogram()
            else:
                self.renderer.draw_spectrogram(self.media.spec)
        if not self.lane_stack.is_y_manual(lane_name):
            self.lane_stack.auto_y(lane_name)

    def visible_trace_names(self) -> List[str]:
        return self.renderer.visible_trace_names(self.analysis)

    # ─────────────────────────────────────────────────────────────────────
    # View sync, playhead, Y-axis delegation
    # ─────────────────────────────────────────────────────────────────────
    def view_range(self) -> Tuple[float, float]:
        return tuple(self.lanes["states"].plot.getViewBox().viewRange()[0])

    def _main_range_changed(self, _vb, rng) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.overview_region.setRegion(rng)
        self._syncing = False

    def center_view_at(self, x: float) -> None:
        if self.analysis is None:
            return
        t0, t1 = self.view_range()
        a = min(max(x - (t1 - t0) / 2, 0.0), max(0.0, self.analysis.duration_sec - (t1 - t0)))
        self.lanes["states"].plot.setXRange(a, a + (t1 - t0), padding=0)

    def scale_view(self, factor: float) -> None:
        if self.analysis is None:
            return
        t0, t1 = self.view_range()
        dur = self.analysis.duration_sec
        width = min(max((t1 - t0) * factor, 0.5), dur)
        a = min(max((t0 + t1) / 2 - width / 2, 0.0), dur - width)
        self.lanes["states"].plot.setXRange(a, a + width, padding=0)

    def center_on(self, a: float, b: float) -> None:
        t0, t1 = self.view_range()
        w = t1 - t0
        if b - a > w * 0.8:
            w = (b - a) * 1.4
        c = (a + b) / 2
        self.lanes["states"].plot.setXRange(c - w / 2, c + w / 2, padding=0)

    def _tick(self) -> None:
        if self.video_btn.isChecked():
            self.video_window.sync()
        if not self.player.loaded:
            return
        t = self.player.position
        self.lane_stack.follow_playhead(t)
        follow_line(self.overview_playhead, self.overview.getViewBox(), t)

    def player_toggle(self) -> None:
        self.player.toggle()

    def toggle_source(self) -> None:
        if not self.source_btn.isEnabled():
            return
        self.player.toggle_source()
        self._show_source(self._source_text())

    def use_source(self, source: str) -> None:
        self.player.source = source
        self._show_source(self._source_text())

    def _source_text(self) -> str:
        loading = "" if self.player.has(SOURCE_FILTERED) else "  (filtered loading…)"
        return "Stems" + loading if self.player.source == SOURCE_STEMS else f"{self.player.source.capitalize()} audio{loading}"

    def _show_source(self, text: str, enabled: bool = True) -> None:
        self.source_btn.setText(text)
        self.source_btn.setEnabled(enabled)
        self.source_btn.updateGeometry()

    def zoom_y(self, lane_name: str, center: float, factor: float) -> None:
        self.lane_stack.zoom_y(lane_name, center, factor, self.fingerprint)

    def pan_y(self, lane_name: str, dy: float, *, final: bool) -> None:
        self.lane_stack.pan_y(lane_name, dy, final=final, fingerprint=self.fingerprint)

    def reset_y(self, lane_name: str) -> None:
        self.lane_stack.reset_y(lane_name, self.fingerprint)

    # ─────────────────────────────────────────────────────────────────────
    # Mouse interaction & hover inspection
    # ─────────────────────────────────────────────────────────────────────
    def click(self, lane: str, x: float, y: float) -> None:
        self.gain_editor.select(None)
        self.recovery_editor.select(None)
        self.seek(x)
        if lane == "states" and self.doc is not None and ROW_ANN[0] <= y <= ROW_ANN[1]:
            self.selected = an.span_at(self.doc.spans, x)
            self._draw_annotation()

    def seek(self, x: float) -> None:
        self.player.seek(x)
        if self.player.loaded:
            self.lane_stack.set_playhead(self.player.position)
            self.overview_playhead.setValue(self.player.position)
        self._tick()

    def delete_selection(self) -> None:
        if not self.delete_point():
            self.delete_span()

    def delete_point(self) -> bool:
        return self.recovery_editor.delete_selected() or self.gain_editor.delete_selected()

    def cancel_point_add(self) -> None:
        self.gain_editor.add_btn.setChecked(False)
        self.recovery_editor.add_btn.setChecked(False)

    def set_region(self, region: Optional[Tuple[float, float]], final: bool) -> None:
        if region is not None:
            a, b = sorted(region)
            region = (a, b) if b - a > 1e-3 else None
        self.region = region
        self.lane_stack.set_region(region)
        if final:
            self.player.set_loop(region)

    def preview_region(
        self,
        kind: str,
        region: Tuple[float, float],
        final: bool,
        replacing: Optional[an.Span] = None,
    ) -> None:
        a, b = sorted(region)
        if not final:
            self.renderer.draw_region_preview(kind, (a, b))
            return
        self.renderer.draw_region_preview(kind, None)
        if self.doc is None:
            return
        dur = self.doc.ann.duration_sec
        if replacing is not None:
            self.doc.apply(lambda s: an.resize_region(s, replacing, a, b, dur))
        else:
            self.doc.apply(lambda s: an.paint_region(s, kind, a, b, dur))

    def region_annotation_edge_at(self, vb: pg.ViewBox, x: float, y: float) -> Optional[Tuple[an.Span, str]]:
        if self.doc is None or not (ROW_ANN[0] <= y <= ROW_ANN[1]):
            return None
        px = self._sec_per_px(vb)
        best = None
        for s in self.doc.spans:
            if s.kind not in an.REGIONS or s.end < x - 10 * px or s.start > x + 10 * px:
                continue
            for side, t in (("start", s.start), ("end", s.end)):
                d = abs(t - x) / px
                if d <= 6 and (best is None or d < best[0]):
                    best = (d, s, side)
        return (best[1], best[2]) if best else None

    def region_edge_at(self, vb: pg.ViewBox, x: float) -> Optional[str]:
        if self.region is None:
            return None
        distances = [abs(x - edge) for edge in self.region]
        index = int(np.argmin(distances))
        return ("start", "end")[index] if distances[index] <= 6 * self._sec_per_px(vb) else None

    def resize_region(self, side: str, fixed: float, x: float, *, final: bool) -> None:
        duration = self.player.duration
        if not duration and self.analysis is not None:
            duration = self.analysis.duration_sec
        minimum = 0.002
        if side == "start":
            region = (float(np.clip(x, 0, max(0, fixed - minimum))), fixed)
        else:
            region = (fixed, float(np.clip(x, fixed + minimum, max(duration, fixed + minimum))))
        self.set_region(region, final=final)

    @staticmethod
    def _sec_per_px(vb: pg.ViewBox) -> float:
        (t0, t1), _ = vb.viewRange()
        return (t1 - t0) / max(1.0, vb.width())

    def _on_mouse_moved(self, scene_pos, lane: Lane) -> None:
        vb = lane.plot.getViewBox()
        near_edge = (
            vb.sceneBoundingRect().contains(scene_pos)
            and self.region_edge_at(vb, vb.mapSceneToView(scene_pos).x()) is not None
        )
        cursor = (
            QtCore.Qt.CursorShape.SizeHorCursor
            if near_edge
            else (
                QtCore.Qt.CursorShape.CrossCursor
                if (
                    lane.name == "signal" and self.gain_editor.add_btn.isChecked()
                    or lane.name == "bpm" and self.recovery_editor.add_btn.isChecked()
                )
                else QtCore.Qt.CursorShape.ArrowCursor
            )
        )
        lane.widget.viewport().setCursor(cursor)
        self.recovery_editor.hover_label.hide()
        if self.analysis is None or not lane.plot.sceneBoundingRect().contains(scene_pos):
            return
        pt = vb.mapSceneToView(scene_pos)
        self.status.setText(f"{clock_text(pt.x())}   {pt.x():.3f} s   {lane.name}: {pt.y():.4g}")
        recovery_tip = self.recovery_editor.hover_text(scene_pos) if lane.name == "bpm" else ""
        if lane.name == "bpm" and not self._bpm_held and recovery_tip:
            QtWidgets.QToolTip.hideText()
            self.recovery_editor.show_hover(scene_pos, recovery_tip)
            return
        text = self._cut_hover_text(vb, pt.x()) or hover_text_for(
            lane,
            vb,
            pt.x(),
            pt.y(),
            scene_pos,
            sec_per_px=self._sec_per_px(vb),
            analysis=self.analysis,
            peak_kinds=self.renderer.peak_kinds,
            annotation_spans=self.doc.spans if self.doc is not None else None,
            disagreements=self.disagreements,
            recovery_hover_text=recovery_tip,
        )
        view = lane.widget
        if text:
            gpos = view.mapToGlobal(view.mapFromScene(scene_pos))
            QtWidgets.QToolTip.showText(gpos + QtCore.QPoint(14, 10), text, view)
        else:
            QtWidgets.QToolTip.hideText()

    def _cut_hover_text(self, vb: pg.ViewBox, x: float) -> str:
        near = [t for t in (self.doc.cuts if self.doc else ()) if abs(t - x) <= 3 * self._sec_per_px(vb)]
        return f"Cut at {clock_text(near[0])}\nThe two sides are analyzed as separate recordings" if near else ""

    # ─────────────────────────────────────────────────────────────────────
    # Annotation lifecycle & editing
    # ─────────────────────────────────────────────────────────────────────
    def _open_annotation_for_recording(self) -> None:
        a = self.analysis
        found = an.find_for_recording(self.path, self.fingerprint)
        if found:
            self._set_doc(AnnotationDoc(an.load(found), found, draft=False))
        else:
            ann = an.Annotation(self.fingerprint, a.duration_sec, Path(self.path).name, self.algo_spans)
            self._set_doc(AnnotationDoc(ann, None, draft=True))

    def _set_doc(self, doc: AnnotationDoc) -> None:
        self.doc = doc
        doc.changed.connect(self._on_doc_changed)
        self.selected = None
        self._update_annotation_status()

    def _update_annotation_status(self) -> None:
        doc = self.doc
        self.open_labels_btn.setEnabled(doc is not None)
        self.save_labels_btn.setEnabled(doc is not None)
        self.annotation_dirty.setVisible(doc is not None and doc.dirty)
        if doc is None:
            text, tone = "Labels unavailable", "muted"
            detail = tip = "Waiting for analysis" if self.path else "Open a recording to view labels"
        elif doc.draft:
            text, tone = ("Edited draft" if doc.dirty else "Analysis draft"), "info"
            detail = tip = "No label file loaded · Review the Annotation row, then save your labels"
        else:
            count = len(doc.spans)
            text, tone = ("Labels loaded", "success") if count else ("Empty annotation", "warning")
            source = doc.path.name if doc.path else "Annotation"
            cuts = len(doc.cuts)
            cut_text = f", {cuts:,} {'cut' if cuts == 1 else 'cuts'}" if cuts else ""
            detail = f"{count:,} {'label' if count == 1 else 'labels'}{cut_text} · {source}"
            tip = str(doc.path) if doc.path else detail
        badge = self.annotation_badge
        badge.setText(text)
        if badge.property("badge") != tone:
            badge.setProperty("badge", tone)
            badge.style().unpolish(badge)
            badge.style().polish(badge)
        badge.setToolTip(tip)
        self.annotation_detail.setText(detail)
        self.annotation_detail.setToolTip(tip)

    def open_annotation_file(self) -> None:
        if self.analysis is None or not self.maybe_close():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Annotation", str(Path(self.path).parent),
            f"Annotations (*{an.SUFFIX});;JSON (*.json)",
        )
        if not path:
            return
        target: Optional[Path] = Path(path)
        folder = target.parent
        try:
            ann = an.load(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            QtWidgets.QMessageBox.warning(
                self, "Could not open labels",
                f"Could not read {Path(path).name} as an Annotation. Your current labels are unchanged.\n\n{exc}",
            )
            return
        if ann.fingerprint != self.fingerprint:
            r = QtWidgets.QMessageBox.warning(
                self, "Different recording",
                "This Annotation was made on different audio (fingerprint mismatch). Open it anyway?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            )
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            ann = replace(ann, fingerprint=self.fingerprint)
            target = None  # a borrowed copy: saving must not replace the other recording's labels
        self._set_doc(AnnotationDoc(ann, target, draft=False))
        self.settings.last_annotation_folder = folder
        self._on_doc_changed()

    def _edit_target(self) -> Optional[an.Span]:
        if self.doc is None:
            return None
        if self.selected is not None and self.selected in self.doc.spans:
            return self.selected
        return an.span_at(self.doc.spans, self.player.position)

    def place(self, kind: str) -> None:
        if self.doc is None:
            return
        length = float(EngineConfig.from_dict(self.analysis.params).timeline.sound_nominal_sec)
        t = self.player.position
        self.doc.apply(lambda s: an.place_sound(s, kind, t, length, self.analysis.duration_sec))

    def delete_span(self) -> None:
        target = self._edit_target()
        if target is not None:
            self.selected = None
            self.doc.apply(lambda s: an.delete(s, target))

    def relabel_span(self) -> None:
        target = self._edit_target()
        if target is not None and target.kind in an.SOUNDS:
            self.selected = None
            self.doc.apply(lambda s: an.relabel(s, target))

    def toggle_cut(self) -> None:
        """Mark that the recording is not continuous at the playhead, or remove the cut that is there."""
        if self.doc is None or self.analysis is None:
            return
        before, t = self.doc.cuts, self.player.position
        reach = 6 * self._sec_per_px(self.lanes["states"].plot.getViewBox())
        if not self.doc.apply_cuts(lambda cuts: an.toggle_cut(cuts, t, self.doc.ann.duration_sec, reach)):
            self.status.setText("Move the playhead to the cut first, then press C.")
            return
        at = (set(before) ^ set(self.doc.cuts)).pop()
        self.status.setText(
            f"{'Removed the cut' if at in before else 'Cut'} at {clock_text(at)}. Ctrl+R to re-run; Ctrl+S to save.")

    def flip_at_playhead(self) -> None:
        if self.doc is not None:
            t = self.player.position
            ctrl = QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
            flip = an.flip_before if ctrl else an.flip_after
            self.doc.apply(lambda s: flip(s, t))

    def replace_region_from_algorithm(self) -> None:
        if self.doc is None or self.region is None:
            self.status.setText("Shift+drag a region first, then press A to replace it with the algorithm's output.")
            return
        a, b = self.region
        self.doc.apply(lambda s: an.replace_region(s, a, b, self.algo_spans))

    def undo(self) -> None:
        if self.trend_editor.undo():
            return
        if self.doc:
            self.selected = None
            self.doc.undo()

    def redo(self) -> None:
        if self.trend_editor.redo():
            return
        if self.doc:
            self.selected = None
            self.doc.redo()

    def _on_doc_changed(self) -> None:
        self._update_annotation_status()
        if self.doc is None or self.analysis is None:
            return
        self.disagreements = an.disagreements(self.doc.spans, self.algo_spans)
        if self.selected is not None and self.selected not in self.doc.spans:
            self.selected = None
        self._draw_annotation()
        self.renderer.draw_cuts(self.doc.cuts, self.overview)
        self.analysis.compare_cuts(self.doc.cuts)
        self._update_stale_badge()
        t, instant, smooth = export.annotation_bpm_series(self.doc.spans, self.analysis.params, self.doc.cuts)
        self.renderer.update_ann_bpm_data(t, instant, smooth)
        self._update_bpm_extremes()
        self._update_trend()
        self._issues_timer.start()
        self.stem_mixer.labels_changed()
        self._emit_title()

    def _emit_title(self) -> None:
        if not self.path:
            self.title_changed.emit("")
            return
        name = Path(self.path).name
        mark = ""
        if self.doc is not None:
            mark = " [draft]" if self.doc.draft else ""
            mark += " *" if self.doc.dirty else ""
        self.title_changed.emit(f"{name}{mark}")

    def save_annotation(self) -> bool:
        if self.doc is None:
            return False
        protected = pcg_audio.is_inside(self.path, self.settings.protected_folders)
        target = self.doc.path
        if protected:
            folder = self.settings.last_annotation_folder or downloads_dir()
            start = folder / an.sidecar_path(self.path).name
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Annotation (recording is in a protected folder)", str(start),
                f"Annotations (*{an.SUFFIX})", options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
            )
            if not path:
                return False
            target = Path(path)
            owner = an.fingerprint_in(target)
            if owner is not None and owner != self.doc.ann.fingerprint:
                r = QtWidgets.QMessageBox.warning(
                    self, "Different recording",
                    f"{target.name} holds the labels of a different recording. Replace them?",
                    QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.No,
                )
                if r != QtWidgets.QMessageBox.StandardButton.Yes:
                    return False
        elif target is None:
            target = an.new_sidecar_path(self.path, self.doc.ann.fingerprint)
        self.doc.save_to(target)
        self.settings.last_annotation_folder = target.parent
        self.status.setText(f"Saved {target}")
        return True

    # ─────────────────────────────────────────────────────────────────────
    # Issues panel & header summary
    # ─────────────────────────────────────────────────────────────────────
    def _refresh_issues(self) -> None:
        if self.analysis is not None:
            self.issues_panel.set_issues(self.analysis.defects, self.disagreements)
            self._refresh_summary()

    def _hrv_signal(self):
        """The audio that Annotation beats are timed on, or None if it cannot be read."""
        key = (self.path, self.analysis.channel)
        if self._hrv_audio[0] != key:
            self._hrv_audio = (key, _read_hrv_signal(key))
        return self._hrv_audio[1]

    def _refresh_summary(self) -> None:
        """HRV comes from the Annotation once it is loaded from a file or edited, else from the Analysis.

        Timing every labelled beat takes seconds, so it runs in the background and the last figures stay until then.
        """
        key = (self.path, self.analysis.channel)
        source = self._hrv_source()
        if self._labels_count():
            self._hrv_job = (source, key, self.doc.spans, None, self.analysis.params, self.doc.cuts)
        else:
            wanted = any(n in self.renderer.metas and self._wanted(n) for n in (HRV_RMSSD, HRV_SDNN)) or any(
                m.trend == PLATEAU for m in self.recording_panel.trend_marks())
            self._hrv_job = None
            if wanted and self._hrv_curves[0] != source:
                a = self.analysis
                self._hrv_job = (source, key, None, hrv_compare.analysis_beats(a), a.params, a.cuts)
        self.renderer.hrv.set_curves(self._hrv_curves[1] if self._hrv_curves[0] == source else {})
        self.show_summary()
        self._start_label_hrv()

    def _labels_count(self) -> bool:
        """Whether HRV comes from the Annotation: once it is loaded from a file or edited."""
        return self.doc is not None and (self.doc.dirty or not self.doc.draft)

    def _hrv_source(self) -> Tuple[str, str, str]:
        """Whose beats the HRV curves are to be made of."""
        return self.fingerprint, self.analysis.channel, "labels" if self._labels_count() else self.analysis.created

    def trend_marks_changed(self) -> None:
        if self._hrv_curves[0] == self._hrv_source():
            self.show_summary()
        else:
            self._refresh_summary()

    def show_summary(self) -> None:
        """Fill the summary panel with the figures at hand, without timing beats again."""
        marks = self.recording_panel.trend_marks()
        drawn = self._hrv_curves[1] if self._hrv_curves[0] == self._hrv_source() else {}
        curves = drawn.get(HRV_RMSSD), drawn.get(HRV_SDNN)
        if not self._labels_count():
            plateaus = export.plateau_hrv(self.analysis, marks, *curves)
            self.summary_text.setHtml(summary_html(self.analysis, self.path, plateaus=plateaus))
            return
        key = (self.path, self.analysis.channel)
        hrv = self._label_hrv[1] if self._label_hrv[0] == key else {}
        plateaus = export.plateau_hrv(self.analysis, marks, *curves, self.doc.spans, self.doc.cuts)
        self.summary_text.setHtml(summary_html(
            self.analysis, self.path, hrv, updating=self._hrv_job is not None, plateaus=plateaus))

    def _start_label_hrv(self) -> None:
        """Run the wanted calculation, one at a time: edits made meanwhile are covered by the next one."""
        if self._hrv_running or self._hrv_job is None:
            return
        self._hrv_running = True
        job = self._hrv_job
        cached = self._hrv_audio

        def work() -> None:
            _, key, spans, beats, params, cuts = job
            signal, hrv = None, ({}, {})
            try:
                signal = cached[1] if cached[0] == key else _read_hrv_signal(key)
                hrv = _calculate_hrv(spans, beats, signal, params, cuts)
            except Exception:
                logging.warning("Could not calculate HRV of %s", key[0], exc_info=True)
            try:
                self._label_hrv_ready.emit(job, signal, hrv)
            except RuntimeError:  # the window was closed meanwhile
                pass

        threading.Thread(target=work, daemon=True).start()

    def _on_label_hrv(self, job, signal, hrv) -> None:
        self._hrv_running = False
        if job is not self._hrv_job:
            self._start_label_hrv()
            return
        self._hrv_job = None
        source, key, spans = job[:3]
        self._hrv_audio = (key, signal)
        if spans is not None:
            self._label_hrv = (key, hrv[0])
        self._hrv_curves = (source, hrv[1])
        self.renderer.hrv.set_curves(hrv[1])
        self.show_summary()

    def _jump_to_issue(self, a: float, b: float, message: str) -> None:
        self.center_on(a, b)
        self.status.setText(f"{a:.3f}–{b:.3f}s  {message}")

    def step_issue(self, direction: int) -> None:
        start, end = self.view_range()
        self.issues_panel.step(direction, (start + end) / 2)

    def _update_header(self) -> None:
        a = self.analysis
        bpm = (a.summary or {}).get("bpm") or {}
        gate = (a.summary or {}).get("gate") or {}
        self.algo_badge.setText(f"Algorithm: {a.algorithm_used}")
        self.algo_badge.show()
        parts = []
        if bpm and batch.format_bpm_tag(bpm["start_bpm"], bpm["min_bpm"], bpm["max_bpm"]) not in Path(self.path).stem:
            parts.append(f"{bpm['start_bpm']:.0f} bpm · {bpm['min_bpm']:.0f}–{bpm['max_bpm']:.0f}")
        if a.channel != pcg_audio.CHANNEL_MIXED:
            parts.append(f"{a.channel} channel")
        self.info_label.setText("  ·  ".join(parts))
        self.gate_badge.setVisible(bool(gate.get("failed")))
        self.gate_badge.setToolTip("; ".join(gate.get("reasons") or []))
        self._update_stale_badge()
        self._refresh_summary()

    def _update_stale_badge(self) -> None:
        reasons = self.analysis.stale_reasons
        self.stale_badge.setVisible(bool(reasons))
        self.stale_badge.setToolTip("\n".join(reasons) + "\nCtrl+R to re-run" if reasons else "")

    # ─────────────────────────────────────────────────────────────────────
    # Background analysis workers, context copy, and export
    # ─────────────────────────────────────────────────────────────────────
    def rerun(self) -> None:
        if not self.path or self.worker.running or self.range_worker.running:
            return
        if self._identifying:
            self._rerun_after_open = True  # the saved Analysis (channel, start) is not known yet
            return
        a = self.analysis
        rs = a.run_settings if a else {}
        self.worker.start(
            self.path, str(self.library.root),
            channel=a.channel if a else pcg_audio.CHANNEL_MIXED,
            start_sec=float(rs.get("analysis_start_sec", 0.0)),
            cuts=self.doc.cuts if self.doc is not None else None,
        )
        self.progress_label.setText("Analyzing…")
        self.cancel_btn.show()
        self.rerun_btn.setEnabled(False)
        self.range_btn.setEnabled(False)

    def cancel_analysis(self) -> None:
        self.worker.cancel()
        self.range_worker.cancel()

    def rerun_selection(self) -> None:
        if self.worker.running or self.range_worker.running:
            return
        if not self.path or self.doc is None or self.region is None:
            self.status.setText("Shift+drag a selection first, then choose Re-label selection.")
            return
        a, b = self.region
        a, b = max(0.0, a), min(self.doc.ann.duration_sec, b)
        if b - a < 0.001:
            self.status.setText("Select a range inside the recording.")
            return
        if not _prompt_range_rerun(self, a, b):
            return
        self._range_target = PendingRangeEdit.capture(self.path, self.doc, a, b)
        self.range_worker.start_range(
            self.path, a, b,
            channel=self.analysis.channel if self.analysis else pcg_audio.CHANNEL_MIXED,
            cuts=self.doc.cuts,
        )
        self.progress_label.setText("Re-analyzing selection…")
        self.cancel_btn.show()
        self.rerun_btn.setEnabled(False)
        self.range_btn.setEnabled(False)

    def _on_range_finished(self, result, error: str) -> None:
        target, self._range_target = self._range_target, None
        self.cancel_btn.hide()
        self.rerun_btn.setEnabled(True)
        self.range_btn.setEnabled(True)
        self.progress_label.setText("")
        if target is None or not target.matches(self.path, self.doc):
            return
        if error or result is None:
            self.status.setText("Cancelled" if error == "cancelled" else f"Selection analysis failed: {error}")
            return
        try:
            changed = target.apply(result)
        except SelectionChanged as exc:
            self.status.setText(str(exc))
            return
        self.selected = None
        msg = (
            f"Re-labeled {clock_text(target.start)}–{clock_text(target.end)} with {result.algorithm}: "
            f"{len(result.spans)} sounds. " + ("Ctrl+Z to undo; Ctrl+S to save." if changed else "Labels unchanged.")
        )
        if result.gate_reasons:
            msg += " Rhythm check: " + "; ".join(result.gate_reasons)
        self.status.setText(msg)

    def _on_worker_progress(self, msg: str) -> None:
        self.progress_label.setText(msg)

    def _on_worker_finished(self, paths: list, error: str) -> None:
        self.cancel_btn.hide()
        self.rerun_btn.setEnabled(True)
        self.range_btn.setEnabled(True)
        if error or not paths:
            self.progress_label.setText(f"Analysis failed: {error}" if error != "cancelled" else "Cancelled")
            return
        self.progress_label.setText("")
        self.refresh_analysis(self.path, paths)

    def refresh_analysis(self, recording_path: str, paths: List[str]) -> None:
        if not self.path or not paths or Path(recording_path).resolve() != Path(self.path).resolve():
            return
        current = self.analysis.channel if self.analysis else None
        chosen = next((p for p in paths if current and p.endswith(f"-{current}.analysis.zip")), paths[0])
        self._load_analysis(chosen, keep_view=self.analysis is not None)
        if not self.player.loaded:
            self._load_audio()
        self.analyses_changed.emit()

    def copy_context(self) -> None:
        if self.analysis is None:
            return
        t0, t1 = self.view_range()
        text = context.window_text(
            self.analysis, t0, t1, recording_path=self.path, visible_traces=self.visible_trace_names(),
            annotation=self.doc.ann if self.doc else None, disagreements=self.disagreements,
        )
        QtWidgets.QApplication.clipboard().setText(text)
        self.status.setText(f"Copied context for {t0:.2f}–{t1:.2f}s ({len(text.splitlines())} lines)")

    def export_dialog(self) -> None:
        if self.analysis is None:
            return
        dlg = ExportDialog(
            self, self.settings, Path(self.path).stem,
            has_annotation=self.doc is not None, has_region=self.region is not None,
        )
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        if dlg.fmt == "stems":
            self._export_stems(dlg.stem_files, dlg.opts, dlg.open_after)
            return
        try:
            self._export(dlg.fmt, Path(dlg.path), dlg.opts)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Export failed", f"{dlg.path}\n\n{e}")
            return
        self.status.setText(f"Exported {dlg.path}")
        if dlg.open_after:
            reveal_in_folder(dlg.path)

    def _export_stems(self, files: Dict[Path, Tuple[str, ...]], opts: dict, open_after: bool) -> None:
        """Split the full-quality recording and write *files* without holding up the app."""
        use_ann = opts["source"] == "annotation" and self.doc is not None
        spans, cuts = (self.doc.spans, self.doc.cuts) if use_ann else (self.algo_spans, self.analysis.cuts)
        job = (self.path, self.analysis.channel, spans, cuts, files, *self._export_range(opts["range"]))
        self.status.setText("Exporting split audio…")

        def work() -> None:
            error = ""
            try:
                stems.write_wavs(*job)
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or type(exc).__name__
            try:
                self._stems_exported.emit([str(p) for p in files], open_after, error)
            except RuntimeError:
                pass  # the window was closed meanwhile

        threading.Thread(target=work).start()  # not a daemon: closing the app lets it finish

    def _on_stems_exported(self, paths: List[str], open_after: bool, error: str) -> None:
        if error:
            self.status.setText("Split audio was not exported")
            QtWidgets.QMessageBox.critical(self, "Export failed", error)
            return
        self.status.setText(f"Exported {', '.join(paths)}")
        if open_after:
            reveal_in_folder(paths[0])

    def _export_range(self, which: str) -> Tuple[float, float]:
        if which == "region" and self.region is not None:
            return tuple(sorted(self.region))
        if which == "whole":
            return 0.0, float("inf")
        return self.view_range()

    def _export(self, fmt: str, path: Path, opts: dict) -> None:
        a = self.analysis
        doc = getattr(self, "doc", None)
        t0, t1 = self._export_range(opts["range"])
        if fmt == "rr":
            use_ann = opts["source"] == "annotation" and doc is not None
            try:
                t, rr, used = export.resolve_rr_series(
                    a,
                    source="annotation" if use_ann else "analysis",
                    annotation_spans=doc.spans if use_ann else None,
                    signal=self._hrv_signal() if use_ann else None,
                    cuts=doc.cuts if use_ann else (),
                )
            except ValueError as exc:
                raise OSError(str(exc)) from exc
            export.write_rr_csv(path, t, rr, used, opts["time_format"], t_range=(t0, t1))
        elif fmt in ("csv", "chart"):
            use_ann = opts["source"] == "annotation" and doc is not None
            try:
                t, bpm, header = export.resolve_bpm_series(
                    a,
                    source="annotation" if use_ann else "analysis",
                    annotation_spans=doc.spans if use_ann else None,
                    smoothed=(fmt == "chart"),
                    cuts=doc.cuts if use_ann else (),
                )
            except ValueError as exc:
                raise OSError(str(exc)) from exc
            if fmt == "chart":
                env = self._envelope_trace()
                if env is None:
                    raise OSError("This Analysis has no envelope to draw the waveform from.")
                img = render_bpm_chart(
                    t, bpm, env.t0, env.dt, env.y, max(t0, 0.0), min(t1, a.duration_sec),
                    bpm_range=opts.get("bpm_range", DEFAULT_BPM_RANGE),
                    uncertain=None if use_ann else export.uncertain_bpm_series(a),
                )
                if not img.save(str(path)):
                    raise OSError("Could not write the image.")
                return
            export.write_bpm_csv(path, t, bpm, header, opts["time_format"], t_range=(t0, t1))
        elif fmt == "context":
            path.write_text(
                context.window_text(
                    a, t0, t1, recording_path=self.path, visible_traces=self.visible_trace_names(),
                    annotation=doc.ann if doc else None, disagreements=self.disagreements,
                ),
                encoding="utf-8",
            )

    def shutdown(self) -> None:
        self.media.clear()
        self.video_window.close()
        self.player.stop()
        self.worker.cancel()
        self._range_target = None
        self.range_worker.cancel()
