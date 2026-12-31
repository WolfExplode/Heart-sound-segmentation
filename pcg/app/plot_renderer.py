"""PyQtGraph plot rendering, trace catalog styling, legends, and BPM extreme markers."""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

from pcg import analysis as A
from pcg import annotation as an
from pcg.clock import clock_text
from pcg.export import reported_bpm_series
from pcg.present import KIND_LINE, KIND_POINTS, KIND_SPANS, LANE_HRV, ROLE_ENVELOPE, ROLE_NOISE, ROLE_S1, ROLE_S2, Trace
from pcg.trend import Marks, Peak, bpm_peak, bpm_trend

from . import theme
from .items import BandsItem, EnvelopeItem, SpanRow, SpanRowsItem, palette_row
from .lane_stack import RR_LANE, SYSTOLE_LANE, LaneStack
from .lanes import Lane, whole_data_bounds
from .media_loader import ORIGINAL_ENVELOPE
from .readout import PEAKS_NOISE, PEAKS_S1, PEAKS_S2, ROW_ALG, ROW_ANN, ROW_BEFORE, ROW_DEF, ROW_DIS
from .deviation_lane import RR_DEVIATION, SYSTOLE_DEVIATION, DeviationLane
from .state import Settings
from .theme import TraceMeta, qcolor
from .widgets import LegendEntry

ANN_BPM = "BPM from Annotation"                 # smoothed like the result curve
ANN_BPM_INSTANT = "Instant BPM from Annotation"  # one value per S1-S1 interval
BPM_TRACE = "BPM"  # the result heart-rate line the high/low marks follow
BPM_TREND = "Rising (orange) / falling (blue)"
BPM_PEAK = "Before / after the peak"

PSEUDO_TRACES = (
    TraceMeta(ORIGINAL_ENVELOPE, "signal", KIND_LINE, theme.DISPLAY),
    TraceMeta(PEAKS_S1, "signal", KIND_POINTS, theme.RESULT, ROLE_S1, visible=True),
    TraceMeta(PEAKS_S2, "signal", KIND_POINTS, theme.RESULT, ROLE_S2, visible=True),
    TraceMeta(PEAKS_NOISE, "signal", KIND_POINTS, theme.RESULT, ROLE_NOISE),
    TraceMeta(ANN_BPM, "bpm", KIND_LINE, theme.ANNOTATION_GROUP, theme.ROLE_ANNOTATION, estimate=True, visible=True),
    TraceMeta(ANN_BPM_INSTANT, "bpm", KIND_POINTS, theme.ANNOTATION_GROUP, theme.ROLE_ANNOTATION),
    TraceMeta(BPM_TREND, "bpm", KIND_SPANS, theme.DISPLAY, visible=True),
    TraceMeta(BPM_PEAK, "bpm", KIND_LINE, theme.DISPLAY),
    TraceMeta(RR_DEVIATION, RR_LANE, KIND_POINTS, theme.DISPLAY, theme.ROLE_RR_DEVIATION, visible=True),
    TraceMeta(SYSTOLE_DEVIATION, SYSTOLE_LANE, KIND_POINTS, theme.DISPLAY, theme.ROLE_SYSTOLE_DEVIATION, visible=True),
)


def legend_label(name: str) -> str:
    """A trace name without its pass, which the legend shows as a tag: 'BPM (Pass 1)' -> 'BPM'."""
    out = re.sub(r"\(Pass \d+(?:, )?", "(", name)
    return re.sub(r"\s*\(\)", "", out).strip()


class PlotRenderer:
    """Owns trace metadata, lazy PyQtGraph items, state/annotation rows, legends, and BPM marks."""

    def __init__(self, stack: LaneStack, settings: Settings):
        self.stack = stack
        self.settings = settings
        self.deviations = {  # by lane
            RR_LANE: DeviationLane(stack, RR_LANE, RR_DEVIATION, "RR", 20.0),
            SYSTOLE_LANE: DeviationLane(stack, SYSTOLE_LANE, SYSTOLE_DEVIATION, "S1-S2", 10.0),
        }
        self.trace_vis: Dict[str, bool] = settings.trace_visibility()
        self.stages_on: Dict[str, bool] = settings.stages()
        self.metas: Dict[str, TraceMeta] = {}
        self.styles: Dict[str, theme.TraceStyle] = {}
        self.peak_kinds: np.ndarray = np.array([], dtype=object)
        self.ann_bpm: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.peak: Optional[Peak] = None  # while it is marked on the graph
        self._cut_lines: List[Tuple[pg.PlotItem, pg.InfiniteLine]] = []

    # ── Trace visibility policy ──────────────────────────────────────────
    def offered(self, m: TraceMeta) -> bool:
        return m.group in theme.ALWAYS_LISTED or m.visible or bool(self.stages_on.get(m.group))

    def wanted(self, name: str) -> bool:
        m = self.metas[name]
        return self.offered(m) and bool(self.trace_vis.get(name, m.visible))

    def clear_catalog(self) -> None:
        self.metas = {}
        self.styles = {}

    def ensure_original_envelope_meta(self, trace: Trace) -> None:
        if ORIGINAL_ENVELOPE not in self.metas:
            self.metas[ORIGINAL_ENVELOPE] = TraceMeta.of(trace)
            self.styles = theme.assign_styles(self.metas.values())

    def clear_plots(self, overview_curve: pg.PlotDataItem) -> None:
        self.ann_bpm = self.peak = None
        for drawn in self.deviations.values():
            drawn.clear()
        self._clear_cuts()
        for lane in self.stack.lanes.values():
            for item in lane.items.values():
                lane.plot.removeItem(item)
            lane.items.clear()
            lane.legend.set_entries([])
        overview_curve.setData([], [])

    def build_catalog(self, analysis: A.Analysis) -> None:
        self.peak_kinds = analysis.peaks.kind()
        # Saved SDNN, RMSSDc and LF/HF curves are not offered: the app shows HRV as RR deviation.
        traces = [t for t in analysis.traces if t.lane != LANE_HRV]
        metas = [TraceMeta.of(t) for t in traces]
        pseudo = {m.lane: [] for m in PSEUDO_TRACES}
        for m in PSEUDO_TRACES:
            pseudo[m.lane].append(m)
        ordered = [m for lane in pseudo.values() for m in lane] + metas
        self.metas = {m.name: m for m in ordered}
        self.styles = theme.assign_styles(ordered)
        for t in traces:
            if t.lane not in self.stack.lanes:
                self.stack.ensure_lane(t.lane)

    # ── Item construction & lifecycle ────────────────────────────────────
    @staticmethod
    def add_item(lane: Lane, item) -> None:
        """Add to the lane, then enable view clipping/decimation (pyqtgraph needs the view first)."""
        lane.plot.addItem(item)
        if isinstance(item, pg.PlotDataItem):
            item.opts["autoDownsampleFactor"] = 1.0
            item.setClipToView(True)
            item.setDownsampling(auto=True, method="peak" if item.opts.get("symbol") is None else "subsample")
            item.dataBounds = whole_data_bounds(item)

    def set_internal(self, lane: Lane, key: str, item) -> None:
        old = lane.items.pop(key, None)
        if old is not None:
            lane.plot.removeItem(old)
        if item is not None and self.stack.is_visible(lane.name):
            lane.items[key] = item
            self.add_item(lane, item)

    def _points_item(self, name: str, x, y, size: float = 5) -> pg.PlotDataItem:
        st = self.styles[name]
        hollow = st.hollow or st.symbol == "x"
        return pg.PlotDataItem(
            x, y, pen=None, symbol=st.symbol, symbolSize=size,
            symbolPen=pg.mkPen(st.color, width=1.2) if hollow else None,
            symbolBrush=None if hollow else qcolor(st.color),
        )

    def _make_trace_item(self, t: Trace):
        st = self.styles[t.name]
        if t.uniform:
            return EnvelopeItem(t.t0, t.dt, t.y, theme.pen(st), fill=qcolor(theme.ENVELOPE_FILL) if st.fill else None)
        if t.kind == KIND_LINE:
            return pg.PlotDataItem(t.times(), t.y, pen=theme.pen(st), connect="finite")
        if t.kind == KIND_POINTS:
            return self._points_item(t.name, t.x, t.y, size=4)
        if t.lane == "states":
            labels = list(t.text) if t.text else ["unknown"] * t.size
            return SpanRowsItem([palette_row(t.x, t.x_end, labels, *ROW_BEFORE)])
        return BandsItem(t.x, t.x_end, st.color, alpha=theme.BAND_ALPHA)

    def set_trace_shown(self, t: Trace, shown: bool) -> None:
        lane = self.stack.lanes[t.lane]
        item = lane.items.get(t.name)
        if not self.stack.is_visible(t.lane):
            if item is not None:
                item.setVisible(shown)
            return
        if shown and item is None:
            item = self._make_trace_item(t)
            lane.items[t.name] = item
            self.add_item(lane, item)
        if item is not None:
            item.setVisible(shown)
        if t.lane == "states":
            self._update_states_range()

    def _update_states_range(self) -> None:
        extra = any(it.isVisible() for name, it in self.stack.lanes["states"].items.items() if not name.startswith("_"))
        self.stack.lanes["states"].plot.setYRange(
            (ROW_BEFORE[0] if extra else ROW_ANN[0]) - 0.05, ROW_DEF[1] + 0.05, padding=0,
        )

    def set_peaks_shown(self, analysis: A.Analysis, name: str, shown: bool) -> None:
        lane = self.stack.lanes["signal"]
        item = lane.items.get(name)
        if not self.stack.is_visible("signal"):
            if item is not None:
                item.setVisible(shown)
            return
        if shown and item is None:
            target = {PEAKS_S1: "S1", PEAKS_S2: "S2", PEAKS_NOISE: "noise"}[name]
            mask = self.peak_kinds == target
            p = analysis.peaks
            item = self._points_item(name, p.time[mask], p.amp[mask], size=5)
            item.setZValue(5)
            lane.items[name] = item
            self.add_item(lane, item)
        if item is not None:
            item.setVisible(shown)

    def set_ann_bpm_shown(self, name: str, shown: bool) -> None:
        lane = self.stack.lanes["bpm"]
        item = lane.items.get(name)
        if not self.stack.is_visible("bpm"):
            if item is not None:
                item.setVisible(shown)
            return
        if item is None:
            if name == ANN_BPM:
                item = pg.PlotDataItem(pen=theme.pen(self.styles[name], alpha=200), connect="finite")
            else:
                item = self._points_item(name, [], [], size=4)
            item.setZValue(4)
            lane.items[name] = item
            self.add_item(lane, item)
            if self.ann_bpm is not None:
                self._set_ann_bpm_data(item, name)
        item.setVisible(shown)

    def update_ann_bpm_data(self, t: np.ndarray, instant: np.ndarray, smooth: np.ndarray) -> None:
        self.ann_bpm = (t, instant, smooth)
        for name in (ANN_BPM, ANN_BPM_INSTANT):
            item = self.stack.lanes["bpm"].items.get(name)
            if item is not None:
                self._set_ann_bpm_data(item, name)

    def _set_ann_bpm_data(self, item: pg.PlotDataItem, name: str) -> None:
        t, instant, smooth = self.ann_bpm
        if name == ANN_BPM:
            item.setData(t, smooth)
        else:
            known = np.isfinite(instant)  # a cut is a NaN, which only the line needs
            item.setData(t[known], instant[known])

    # ── Cuts ─────────────────────────────────────────────────────────────
    def _clear_cuts(self) -> None:
        for plot, line in self._cut_lines:
            plot.removeItem(line)
        self._cut_lines = []

    def draw_cuts(self, cuts: Sequence[float], overview: pg.PlotItem) -> None:
        """A line through every lane wherever the recording is not continuous."""
        self._clear_cuts()
        pen = pg.mkPen(theme.CUT_COLOR, width=1.5, style=QtCore.Qt.PenStyle.DashDotLine)
        for plot in (overview, *(lane.plot for lane in self.stack.lanes.values())):
            for t in cuts:
                line = pg.InfiniteLine(t, angle=90, pen=pen)
                line.setZValue(40)
                plot.addItem(line, ignoreBounds=True)
                self._cut_lines.append((plot, line))

    # ── Specialized lane layers ──────────────────────────────────────────
    def draw_states(self, analysis: A.Analysis) -> None:
        lane = self.stack.lanes["states"]
        s = analysis.states
        start, end, names = s.start, s.end, list(s.state)
        order = np.argsort(start, kind="stable")
        later = np.zeros(len(start), dtype=bool)
        earlier = np.zeros(len(start), dtype=bool)
        run_end, run_idx = -np.inf, -1
        for i in order:
            if start[i] < run_end - 1e-9:
                later[i] = True
                earlier[run_idx] = True
            if end[i] > run_end:
                run_end, run_idx = end[i], i
        earlier &= ~later
        full = ~(later | earlier)
        mid = (ROW_ALG[0] + ROW_ALG[1]) / 2
        rows = []
        for mask, y0, y1, outline in (
            (full, ROW_ALG[0], ROW_ALG[1], None),
            (earlier, mid, ROW_ALG[1], theme.ISSUE),
            (later, ROW_ALG[0], mid, theme.ISSUE),
        ):
            if mask.any():
                rows.append(
                    palette_row(start[mask], end[mask], [names[i] for i in np.nonzero(mask)[0]], y0, y1, outline=outline)
                )
        d = analysis.defects
        if d:
            rows.append(
                palette_row(
                    [x.start for x in d], [max(x.end, x.start + 0.02) for x in d],
                    ["defect"] * len(d), *ROW_DEF, colors=theme.DEFECT_FILLS,
                )
            )
        self.set_internal(lane, "_alg", SpanRowsItem(rows))

    def draw_annotation(
        self,
        spans: an.Spans,
        disagreements: Sequence[an.Disagreement],
        selected: Optional[an.Span],
    ) -> None:
        lane = self.stack.lanes["states"]
        rows = []
        if spans:
            rows.append(
                palette_row(
                    [s.start for s in spans], [s.end for s in spans],
                    [f"{s.kind}|{s.origin}" for s in spans], *ROW_ANN, colors=theme.ANNOTATION_FILLS,
                )
            )
            clipped = [s for s in spans if s.clipped]
            if clipped:
                rows.append(
                    palette_row(
                        [s.start for s in clipped], [s.end for s in clipped], ["c"] * len(clipped),
                        ROW_ANN[1] - 0.12, ROW_ANN[1], colors={"c": theme.TEXT},
                    )
                )
        if disagreements:
            rows.append(
                palette_row(
                    [x.start for x in disagreements], [x.end for x in disagreements],
                    [x.kind for x in disagreements], *ROW_DIS, colors=theme.DISAGREEMENT_FILLS,
                )
            )
        if selected is not None:
            rows.append(
                SpanRow(
                    np.array([selected.start]), np.array([selected.end]), [qcolor(theme.ACCENT, 0)], np.array([0]),
                    ROW_ANN[0] - 0.04, ROW_ANN[1] + 0.04, outline=qcolor(theme.ACCENT),
                )
            )
        self.set_internal(lane, "_ann", SpanRowsItem(rows))

    def draw_region_preview(self, kind: str, region: Optional[Tuple[float, float]]) -> None:
        lane = self.stack.lanes["states"]
        if region is None:
            self.set_internal(lane, "_region_preview", None)
            return
        a, b = sorted(region)
        color = theme.NO_HEARTBEAT if kind == an.NO_HEARTBEAT else theme.NOISE
        self.set_internal(
            lane,
            "_region_preview",
            SpanRowsItem([SpanRow(np.array([a]), np.array([b]), [qcolor(color, 140)], np.array([0]), *ROW_ANN)]),
        )

    def draw_spectrogram(self, spec) -> None:
        lane = self.stack.lanes["spectrogram"]
        if spec is None:
            self.set_internal(lane, "_spec", None)
            return
        t0, dt, f_top, db = spec
        img = pg.ImageItem(db, autoDownsample=True)
        img.setColorMap(pg.colormap.get("inferno"))
        lo, hi = np.percentile(db[:: max(1, len(db) // 2000)], [5, 99.5]) if len(db) else (0.0, 1.0)
        img.setLevels((float(lo), float(hi)))
        img.setRect(QtCore.QRectF(t0 - dt / 2, 0, len(db) * dt, f_top))
        img.setZValue(-20)
        self.set_internal(lane, "_spec", img)

    @staticmethod
    def envelope_trace(analysis: A.Analysis) -> Optional[Trace]:
        found = next((t for t in analysis.traces if t.role == ROLE_ENVELOPE and t.uniform), None)
        return found or analysis.trace("Algorithm envelope")

    def draw_overview(self, analysis: A.Analysis, overview_plot: pg.PlotItem, overview_curve: pg.PlotDataItem) -> None:
        t = self.envelope_trace(analysis)
        if t is not None and t.size:
            n_bins = 3000
            y = np.abs(t.y)
            per = max(1, len(y) // n_bins)
            k = len(y) // per
            yy = y[: k * per].reshape(k, per).max(axis=1)
            xx = t.t0 + (np.arange(k) * per + per / 2) * t.dt
            overview_curve.setData(xx, yy)
            top = float(np.percentile(yy, 99.5)) if len(yy) else 1.0
            overview_plot.setYRange(0, top * 1.15, padding=0)
        else:
            overview_curve.setData([], [])

    # ── Legends, dimming, BPM extremes, signal Y-range ───────────────────
    def fill_legends(self) -> None:
        rank = {g: i for i, g in enumerate(theme.stage_order(m.group for m in self.metas.values()))}
        by_lane: Dict[str, List[TraceMeta]] = {n: [] for n in self.stack.lanes}
        for m in self.metas.values():
            if self.offered(m):
                by_lane.setdefault(m.lane, []).append(m)
        for lane_name, metas in by_lane.items():
            metas.sort(key=lambda m: rank.get(m.group, len(rank)))
            entries, prev = [], None
            for m in metas:
                debug = m.group not in theme.ALWAYS_LISTED
                entries.append(
                    LegendEntry(
                        name=m.name,
                        label=legend_label(m.name),
                        tag=theme.STAGE_TAGS.get(m.group, m.group),
                        kind=m.kind,
                        style=self.styles[m.name],
                        shown=bool(self.trace_vis.get(m.name, m.visible)),
                        edge=theme.stage_color(m.group) if debug and not m.visible else "",
                        divider=prev is not None and m.group != prev,
                    )
                )
                prev = m.group
            self.stack.lanes[lane_name].legend.set_entries(entries)

    @staticmethod
    def highlight(lane: Lane, name: Optional[str]) -> None:
        for key, item in lane.items.items():
            if key.startswith("_") and lane.name != "states":
                continue
            item.setOpacity(1.0 if name is None or key == name else theme.DIM_OPACITY)

    def bpm_extreme_source(self, analysis: A.Analysis) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
        lane = self.stack.lanes["bpm"]
        if not self.stack.is_visible("bpm"):
            return None
        ann = lane.items.get(ANN_BPM)
        if self.ann_bpm is not None and len(self.ann_bpm[0]) and ann is not None and ann.isVisible():
            return self.ann_bpm[0], self.ann_bpm[2], theme.ANNOTATION, "  annotation"
        t, line = analysis.trace(BPM_TRACE), lane.items.get(BPM_TRACE)
        if t is not None and line is not None and line.isVisible():
            return (*reported_bpm_series(analysis), theme.METRIC, "")
        return None

    def update_bpm_extremes(self, analysis: A.Analysis, *, on_jump: Callable[[float], None]) -> None:
        lane = self.stack.lanes["bpm"]
        marks = [lane.items.get(k) for k in ("_bpm_marks", "_bpm_max", "_bpm_min")]
        src = self.bpm_extreme_source(analysis)
        idx = np.nonzero(np.isfinite(src[1]))[0] if src is not None else np.array([], dtype=int)
        if not len(idx):
            for m in marks:
                if m is not None:
                    m.setVisible(False)
            lane.legend.set_footer([])
            return
        if marks[0] is None:
            scatter = pg.ScatterPlotItem(brush=None, size=9, symbol="o")
            scatter.setZValue(30)
            lane.items["_bpm_marks"] = scatter
            lane.plot.addItem(scatter, ignoreBounds=True)
            for key in ("_bpm_max", "_bpm_min"):
                label = pg.TextItem(color=theme.TEXT, fill=qcolor(theme.SURFACE_0, 215))
                label.setFont(theme.mono_font(8.5))
                label.setZValue(31)
                lane.items[key] = label
                lane.plot.addItem(label, ignoreBounds=True)
            marks = [lane.items[k] for k in ("_bpm_marks", "_bpm_max", "_bpm_min")]
        times, vals = src[0][idx], src[1][idx]
        picks = (("_bpm_max", "max", int(np.argmax(vals))), ("_bpm_min", "min", int(np.argmin(vals))))
        marks[0].setPen(pg.mkPen(src[2], width=1.5))
        marks[0].setData([times[i] for *_, i in picks], [vals[i] for *_, i in picks])
        marks[0].setVisible(True)
        footer = []
        for key, word, i in picks:
            at, bpm = float(times[i]), float(vals[i])
            label = lane.items[key]
            label.setText(f"{word} {bpm:.1f} bpm · {clock_text(at)[:8]}{src[3]}")
            label.setPos(at, bpm)
            label.setVisible(True)
            footer.append(
                (
                    f"{word} {bpm:.1f} bpm · {clock_text(at)[:8]}",
                    f"{'Highest' if word == 'max' else 'Lowest'} BPM of the whole recording"
                    f"{' (smoothed Annotation)' if src[3] else ''}. Click to jump there.",
                    lambda at=at: on_jump(at),
                )
            )
        self.anchor_bpm_labels()
        lane.legend.set_footer(footer)

    def anchor_bpm_labels(self) -> None:
        """Keep the high/low labels inside the plot: one near its left or right edge extends inwards."""
        lane = self.stack.lanes["bpm"]
        v0, v1 = lane.plot.getViewBox().viewRange()[0]
        for key, y in (("_bpm_max", 1.35), ("_bpm_min", -0.35)):
            label = lane.items.get(key)
            if label is not None and label.isVisible():
                frac = (label.pos().x() - v0) / max(1e-9, v1 - v0)
                anchor = pg.Point(0.0 if frac < 0.12 else 1.0 if frac > 0.88 else 0.5, y)
                if anchor != label.anchor:
                    label.setAnchor(anchor)

    def _set_bands(self, key: str, spans: Sequence[Tuple[float, float]], color: str, alpha: int) -> None:
        lane = self.stack.lanes["bpm"]
        old = lane.items.pop(key, None)
        if old is not None:
            lane.plot.removeItem(old)
        if spans:
            item = lane.items[key] = BandsItem(*zip(*spans), color, alpha)
            lane.plot.addItem(item, ignoreBounds=True)

    def draw_trend(self, source: Optional[Tuple], marks: Marks = (), cuts: Sequence[float] = ()) -> None:
        """Shade where the curve *source* (times, bpm, ...) is rising or falling, stronger where that was marked by
        hand; None removes the shading."""
        segments = bpm_trend(*source[:2], marks, cuts) if source is not None else ()
        for trend, color in theme.TREND_COLORS.items():
            for by_hand, suffix, alpha in ((False, "", theme.BAND_ALPHA), (True, "_hand", theme.TREND_HAND_ALPHA)):
                spans = [(s.start, s.end) for s in segments if s.trend == trend and s.by_hand == by_hand]
                self._set_bands(f"_trend_{trend}{suffix}", spans, color, alpha)

    def draw_trend_preview(self, trend: str, region: Optional[Tuple[float, float]]) -> None:
        """The stretch being marked by hand, while it is dragged out."""
        color = theme.TREND_COLORS.get(trend, theme.TEXT_3)
        self._set_bands("_trend_preview", [tuple(sorted(region))] if region else [], color, theme.TREND_HAND_ALPHA)

    def draw_peak(self, source: Optional[Tuple], marks: Marks = (), cuts: Sequence[float] = ()) -> None:
        """Mark the peak of the curve *source* (times, bpm, ...) and its two sides; None removes the mark."""
        lane = self.stack.lanes["bpm"]
        old = lane.items.pop("_peak", None)
        if old is not None:
            lane.plot.removeItem(old)
        self.peak = bpm_peak(*source[:2], marks, cuts) if source is not None else None
        if self.peak is None:
            return
        pen = pg.mkPen(theme.PEAK_COLOR, width=1.5, style=QtCore.Qt.PenStyle.DashLine)
        line = pg.InfiniteLine(self.peak.time, angle=90, pen=pen)
        for text, anchor in (("before the peak", (1.05, 0.5)), ("after the peak", (-0.05, 0.5))):
            label = pg.InfLineLabel(line, text, position=0.08, color=theme.PEAK_COLOR,
                                    fill=qcolor(theme.SURFACE_0, 215), anchors=[anchor, anchor])
            label.setFont(theme.mono_font(8.5))
        lane.items["_peak"] = line
        lane.plot.addItem(line, ignoreBounds=True)

    def peak_distance_text(self, at: float) -> str:
        """How long before or after the marked peak *at* (seconds) is; empty when none is marked or a cut is between."""
        if self.peak is None or not self.peak.reaches(at):
            return ""
        minutes, seconds = divmod(int(round(abs(at - self.peak.time))), 60)
        return f"{minutes}:{seconds:02d} {'after' if at >= self.peak.time else 'before'} the peak"

    def visible_trace_names(self, analysis: A.Analysis) -> List[str]:
        out = []
        for lane in self.stack.lanes.values():
            if not self.stack.is_visible(lane.name):
                continue
            for name, item in lane.items.items():
                if not name.startswith("_") and item.isVisible() and analysis.trace(name) is not None:
                    out.append(name)
        return out

    def signal_y_range(
        self,
        analysis: Optional[A.Analysis],
        original_envelope: Optional[Trace],
        *,
        gain_active: bool,
    ) -> Optional[Tuple[float, float]]:
        algorithm = self.envelope_trace(analysis) if analysis is not None else None
        if original_envelope is None and algorithm is None:
            return None
        arrays = [algorithm.y] if algorithm is not None else []
        if original_envelope is not None and ORIGINAL_ENVELOPE in self.metas and self.wanted(ORIGINAL_ENVELOPE):
            arrays.append(original_envelope.y)
        top, lo = 0.0, 0.0
        for y in arrays:
            env_lo, env_top = self._envelope_bounds(y)
            lo, top = min(lo, env_lo), max(top, env_top)
        hi = top * 1.12 if np.isfinite(top) and top > lo else lo + 1.0
        if gain_active:
            lo = min(lo, -hi * 0.65)
        return lo, hi

    @staticmethod
    def _envelope_bounds(y: np.ndarray) -> Tuple[float, float]:
        per = max(1, len(y) // 4000)
        k = len(y) // per
        with np.errstate(all="ignore"):
            maxima = np.nanmax(y[: k * per].reshape(k, per), axis=1) if k else y
            top = float(np.nanpercentile(maxima, 99)) if len(maxima) else 1.0
            lo = float(min(0.0, np.nanmin(y))) if len(y) else 0.0
        return lo, top
