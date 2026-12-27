"""Mute, solo and volume of the S1, S2 and rest stems of the open recording, heard as it plays.

The stems follow the labels on screen: a corrected label splits the audio again. They last for the open recording.
"""
from __future__ import annotations

import threading
from typing import Dict

import numpy as np
from PySide6 import QtCore, QtWidgets

from pcg import stems
from pcg.annotation import SOUNDS

from .audio import SOURCE_ORIGINAL, SOURCE_STEMS

_NAMES = {stems.S1: "S1", stems.S2: "S2", stems.REST: "Everything else"}
_MIN_DB, _MAX_DB = -40, 12  # the lowest is silence
_EDIT_PAUSE_MS = 800  # after the last label edit


class _Strip(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, name: str):
        super().__init__()
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        label = QtWidgets.QLabel(name)
        self.mute = QtWidgets.QPushButton("Mute", checkable=True)
        self.solo = QtWidgets.QPushButton("Solo", checkable=True)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(_MIN_DB, _MAX_DB)
        self.slider.setFixedWidth(110)
        self.slider.setAccessibleName(f"{name} volume")
        self.value = QtWidgets.QLabel()
        self.value.setFixedWidth(48)
        self.value.setProperty("tone", "secondary")
        for button, does in ((self.mute, "Silence"), (self.solo, "Hear only")):
            button.setToolTip(f"{does} {name}")
            button.setAccessibleName(f"{button.text()} {name}")
            button.toggled.connect(self.changed)
        for w in (self.mute, self.solo, self.slider):
            w.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)  # the space bar plays
        for w in (label, self.mute, self.solo, self.slider, self.value):
            row.addWidget(w)
        self.slider.valueChanged.connect(self._moved)
        self._moved(0)

    def _moved(self, db: int) -> None:
        self.value.setText("silent" if db == _MIN_DB else f"{db:+d} dB" if db else "0 dB")
        self.changed.emit()

    @property
    def gain(self) -> float:
        db = self.slider.value()
        return 0.0 if db == _MIN_DB else 10 ** (db / 20)


class StemMixer(QtWidgets.QFrame):
    _done = QtCore.Signal(int, object, str)  # token, stems, error

    def __init__(self, ws):
        super().__init__(ws)
        self.ws = ws
        self.setObjectName("header")
        self.button = QtWidgets.QPushButton("Stems", checkable=True)
        self.button.setToolTip("Split the audio into S1, S2 and everything else, and set the volume of each")
        self.button.toggled.connect(self._shown)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(12, 4, 10, 4)
        row.setSpacing(18)
        self.strips: Dict[str, _Strip] = {name: _Strip(_NAMES[name]) for name in stems.STEMS}
        for strip in self.strips.values():
            strip.changed.connect(self._publish)
            row.addWidget(strip)
        self.reset_btn = QtWidgets.QPushButton("Reset", clicked=self.reset)
        self.reset_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.status = QtWidgets.QLabel()
        self.status.setProperty("tone", "accent")
        row.addWidget(self.reset_btn)
        row.addWidget(self.status)
        row.addStretch(1)
        self._token = 0
        self._running = False
        self._labels = None  # those the stems in the player were made from
        self._timer = QtCore.QTimer(self, singleShot=True, interval=_EDIT_PAUSE_MS, timeout=self.refresh)
        self._done.connect(self._on_done)
        self.hide()

    # what is heard --------------------------------------------------------------
    def gains(self) -> Dict[str, float]:
        solo = any(s.solo.isChecked() for s in self.strips.values())
        return {
            name: 0.0 if s.mute.isChecked() or (solo and not s.solo.isChecked()) else s.gain
            for name, s in self.strips.items()
        }

    def _publish(self) -> None:
        self.ws.player.set_stem_gains(self.gains())

    def reset(self) -> None:
        for s in self.strips.values():
            s.mute.setChecked(False)
            s.solo.setChecked(False)
            s.slider.setValue(0)

    def _shown(self, on: bool) -> None:
        self.setVisible(on)
        if on:
            self._publish()
            if self.ws.player.has(SOURCE_STEMS):
                self.ws.use_source(SOURCE_STEMS)
            self.refresh()
        else:
            self._timer.stop()
            if self.ws.player.source == SOURCE_STEMS:
                self.ws.use_source(SOURCE_ORIGINAL)

    # splitting ------------------------------------------------------------------
    def clear_recording(self) -> None:
        self._token += 1
        self._labels = None
        self._timer.stop()
        self.status.clear()

    def labels_changed(self) -> None:
        if self.button.isChecked():
            self._timer.start()

    def _current_labels(self):
        doc = self.ws.doc
        spans, cuts = (doc.spans, doc.cuts) if doc is not None else (self.ws.algo_spans, ())
        return tuple((s.kind, s.start, s.end) for s in spans if s.kind in SOUNDS), tuple(cuts)

    def refresh(self) -> None:
        """Split the audio by the labels on screen, unless that is what is playing already."""
        player = self.ws.player
        if not self.button.isChecked() or not player.loaded or self.ws.analysis is None or self._running:
            return  # called again when any of these changes
        labels = self._current_labels()
        if labels == self._labels:
            return
        if not labels[0]:
            self.status.setText("No S1 or S2 labels to split by")
            return
        self._running = True
        self._token += 1
        token, samples, rate = self._token, player.samples(), player.sample_rate
        self._labels = labels
        self.status.setText("Splitting…")
        spans = [stems.Span(*s) for s in labels[0]]

        def work() -> None:
            try:
                out = stems.separate(samples, rate, spans, labels[1])
                self._done.emit(token, {k: out[k] for k in SOUNDS}, "")
            except Exception as exc:  # noqa: BLE001
                self._done.emit(token, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_done(self, token: int, sounds: Dict[str, np.ndarray] | None, error: str) -> None:
        self._running = False
        if token == self._token:
            self.status.setText(f"Could not split: {error}" if error else "")
            if not error:
                first = not self.ws.player.has(SOURCE_STEMS)
                self.ws.player.set_stems(sounds)
                if first and self.button.isChecked():
                    self.ws.use_source(SOURCE_STEMS)
        self.refresh()  # another recording or label may have come meanwhile
