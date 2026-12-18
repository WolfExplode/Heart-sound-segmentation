"""Floating cursor readout widget and workspace hover hit-testing.

``CursorReadout`` is shared by the right-click BPM readout and the recovery endpoint
hover label so edge clamping and styling live in one place. ``hover_text_for`` resolves
tooltips across peaks, states, annotations, disagreements, defects, and annotated traces.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from PySide6 import QtCore, QtWidgets

from pcg import analysis as A
from pcg import annotation as an
from pcg.present import KIND_POINTS, KIND_SPANS

from . import theme
from .lanes import Lane

# States lane rows (y ranges), shared with PlotRenderer and Workspace.
ROW_BEFORE = (-1.0, -0.1)
ROW_ANN = (0.0, 1.0)
ROW_DIS = (1.02, 1.13)
ROW_ALG = (1.15, 2.15)
ROW_DEF = (2.17, 2.28)

PEAKS_S1, PEAKS_S2, PEAKS_NOISE = "Peaks: S1", "Peaks: S2", "Peaks: noise"
HOVER_PX = 8


class CursorReadout(QtWidgets.QLabel):
    """Floating monospace readout clamped inside its parent plot viewport."""

    def __init__(self, viewport: QtWidgets.QWidget):
        super().__init__(viewport)
        self.setObjectName("cursorReadout")
        self.setFont(theme.mono_font())
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def show_at(self, pos: QtCore.QPoint, text: str, *, offset: Tuple[int, int] = (14, 10)) -> None:
        """Display *text* near viewport point *pos*, flipping left/up if it would clip."""
        viewport = self.parentWidget()
        self.setText(text)
        self.adjustSize()
        dx, dy = offset
        x, y = pos.x() + dx, pos.y() + dy
        if viewport is not None:
            if x + self.width() > viewport.width():
                x = pos.x() - self.width() - dx
            if y + self.height() > viewport.height():
                y = pos.y() - self.height() - dy
        self.move(max(0, x), max(0, y))
        self.show()
        self.raise_()


def hover_text_for(
    lane: Lane,
    vb,
    x: float,
    y: float,
    scene_pos,
    *,
    sec_per_px: float,
    analysis: A.Analysis,
    peak_kinds: np.ndarray,
    annotation_spans: Optional[an.Spans],
    disagreements: Sequence[an.Disagreement],
    recovery_hover_text: str = "",
) -> str:
    """Resolve hover tooltip text at *(x, y)* in *lane* (empty string when nothing is hit)."""
    if lane.name == "bpm" and recovery_hover_text:
        return recovery_hover_text

    if lane.name == "signal":
        p = analysis.peaks
        lo = np.searchsorted(p.time, x - HOVER_PX * sec_per_px)
        hi = np.searchsorted(p.time, x + HOVER_PX * sec_per_px)
        best, best_d = None, HOVER_PX
        for i in range(lo, hi):
            name = {"S1": PEAKS_S1, "S2": PEAKS_S2, "noise": PEAKS_NOISE}[peak_kinds[i]]
            item = lane.items.get(name)
            if item is None or not item.isVisible():
                continue
            sp = vb.mapViewToScene(QtCore.QPointF(p.time[i], p.amp[i]))
            d = ((sp.x() - scene_pos.x()) ** 2 + (sp.y() - scene_pos.y()) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            return "\n".join(A.peak_reasoning_text(analysis, best))

    if lane.name == "states":
        if ROW_ALG[0] <= y <= ROW_ALG[1]:
            s = analysis.states
            hits = np.nonzero((s.start <= x) & (s.end >= x))[0]
            parts = []
            for j in hits[:3]:
                src = f" [{s.source[j]}]" if s.source[j] else ""
                parts.append(f"{s.state[j]} {s.start[j]:.3f}–{s.end[j]:.3f}s{src}\n" + "\n".join(s.reasoning[j]))
            return "\n\n".join(parts)
        if ROW_ANN[0] <= y <= ROW_ANN[1] and annotation_spans is not None:
            sp = an.span_at(annotation_spans, x)
            if sp is not None:
                label = "No heartbeat audio" if sp.kind == an.NO_HEARTBEAT else sp.kind
                return f"{label} {sp.start:.3f}–{sp.end:.3f}s ({sp.origin}{', clipped' if sp.clipped else ''})"
        if ROW_DIS[0] - 0.05 <= y <= ROW_DIS[1] + 0.05:
            d = [x_ for x_ in disagreements if x_.start - sec_per_px * 3 <= x <= x_.end + sec_per_px * 3]
            return "\n".join(f"{x_.kind}: {x_.message}" for x_ in d[:5])
        if ROW_DEF[0] - 0.05 <= y <= ROW_DEF[1] + 0.05:
            d = [x_ for x_ in analysis.defects if x_.start - sec_per_px * 3 <= x <= x_.end + sec_per_px * 3]
            return "\n".join(f"{x_.kind}: {x_.message}" for x_ in d[:5])

    for name, item in lane.items.items():
        t = analysis.trace(name)
        if t is None or not item.isVisible() or not t.text:
            continue
        if t.kind == KIND_SPANS:
            hit = np.nonzero((t.x <= x) & (t.x_end >= x))[0]
            if len(hit):
                return f"{t.name}\n{t.text[hit[0]]}"
        elif t.kind == KIND_POINTS:
            hit = np.nonzero(np.abs(t.x - x) <= HOVER_PX * sec_per_px)[0]
            if len(hit):
                return f"{t.name} {t.x[hit[0]]:.3f}s: {t.y[hit[0]]:.4g}\n{t.text[hit[0]]}"
    return ""
