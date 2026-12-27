"""Rises, falls and plateaus marked by hand: hold an arrow key and drag along the heart-rate graph.

They are kept with the recording's metadata, not in its Annotation: saving an Annotation vouches for its heart sounds.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6 import QtCore, QtGui

from pcg.trend import FALLING, LEVEL, PLATEAU, RISING, Marks, paint

from .plot_renderer import BPM_TREND

KEYS = {QtCore.Qt.Key.Key_Up: RISING, QtCore.Qt.Key.Key_Down: FALLING, QtCore.Qt.Key.Key_Right: PLATEAU,
        QtCore.Qt.Key.Key_Left: LEVEL}
_NOT_WITH = (QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.AltModifier
             | QtCore.Qt.KeyboardModifier.ShiftModifier)


class TrendEditor:
    def __init__(self, ws):
        self.ws = ws
        self.held: Optional[str] = None  # the trend whose key is down
        # Each edit with the number of label edits made before it, so that Ctrl+Z goes back through both in order.
        self._undo: List[Tuple[int, Marks]] = []
        self._redo: List[Tuple[int, Marks]] = []

    def load_recording(self) -> None:
        self.held = None
        self._undo.clear()
        self._redo.clear()

    def key_event(self, ev, *, pressed: bool, enabled: bool) -> bool:
        """Follow the arrow keys. True if the key press must not also move a list or value that has the focus."""
        if not ev.isAutoRepeat():
            trend = KEYS[ev.key()]
            if not pressed:
                if self.held == trend:
                    self.held = None
            elif enabled and not ev.modifiers() & _NOT_WITH:
                self.held = trend
        viewport = self.ws.lanes["bpm"].widget.viewport()
        over_graph = viewport.isVisible() and viewport.rect().contains(viewport.mapFromGlobal(QtGui.QCursor.pos()))
        return pressed and self.held is not None and over_graph

    def drag(self, trend: str, a: float, b: float, final: bool) -> None:
        self.ws.renderer.draw_trend_preview(trend, None if final else (a, b))
        if not final or self.ws.analysis is None:
            return
        before = self.ws.recording_panel.trend_marks()
        after = paint(before, trend, a, b, self.ws.analysis.duration_sec)
        if after != before and self._set(after):
            self._undo.append((self._label_edits(), before))
            self._redo.clear()

    def _label_edits(self) -> int:
        return self.ws.doc.undo_depth if self.ws.doc is not None else 0

    def _set(self, marks: Marks) -> bool:
        if not self.ws.recording_panel.set_trend_marks(marks):
            self.ws.status.setText("Mark not saved: this recording's details cannot be written.")
            return False
        self.ws.show_trace(BPM_TREND)
        self.ws.trend_marks_changed()
        return True

    def undo(self) -> bool:
        """Take back the last edit, unless a label was edited after it."""
        if not self._undo or self._undo[-1][0] < self._label_edits():
            return False
        edits, marks = self._undo.pop()
        self._redo.append((edits, self.ws.recording_panel.trend_marks()))
        self._set(marks)
        return True

    def redo(self) -> bool:
        if not self._redo or self._redo[-1][0] > self._label_edits():
            return False
        edits, marks = self._redo.pop()
        self._undo.append((edits, self.ws.recording_panel.trend_marks()))
        self._set(marks)
        return True
