"""Token-guarded asynchronous media loading for the Workspace.

Owns background decoding of playback audio, bandpassed audio, the unfiltered display
envelope, and the on-demand spectrogram. Every in-flight result is checked against
monotonic tokens before emitting public signals so switching recordings or hiding the
spectrogram lane silently drops stale work.
"""
from __future__ import annotations

import threading
from typing import Optional

from PySide6 import QtCore

from pcg import audio as pcg_audio
from pcg.engine import EngineConfig
from pcg.present import KIND_LINE, Trace

from . import theme
from .audio import load_playback_audio, original_audio_envelope, spectrogram

ORIGINAL_ENVELOPE = "Original audio envelope"


class RecordingMedia(QtCore.QObject):
    """Loads playback audio, display envelope, filtered audio, and spectrogram off the UI thread."""

    audio_ready = QtCore.Signal(object, int, object)     # (samples, sr, params)
    filtered_ready = QtCore.Signal(object)               # bandpassed samples
    envelope_ready = QtCore.Signal(object)               # Trace(ORIGINAL_ENVELOPE, ...)
    audio_failed = QtCore.Signal(str)                    # error message
    envelope_failed = QtCore.Signal(str)                 # error message
    spectrogram_ready = QtCore.Signal(object)            # (t0, dt, f_top, db)

    # Internal thread-to-main-thread marshalling signals carrying request tokens.
    _raw_audio_loaded = QtCore.Signal(int, object)
    _raw_filtered_loaded = QtCore.Signal(int, object)
    _raw_envelope_loaded = QtCore.Signal(int, object)
    _raw_audio_error = QtCore.Signal(int, str)
    _raw_envelope_error = QtCore.Signal(int, str)
    _raw_spec_loaded = QtCore.Signal(int, object)

    def __init__(self, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.audio_token: int = 0
        self.spec_token: int = 0
        self.original_envelope: Optional[Trace] = None
        self.spec = None

        self._raw_audio_loaded.connect(self._on_audio_loaded)
        self._raw_filtered_loaded.connect(self._on_filtered_loaded)
        self._raw_envelope_loaded.connect(self._on_envelope_loaded)
        self._raw_audio_error.connect(self._on_audio_error)
        self._raw_envelope_error.connect(self._on_envelope_error)
        self._raw_spec_loaded.connect(self._on_spec_loaded)

    def clear(self) -> None:
        """Invalidate all in-flight work and release cached display arrays."""
        self.audio_token += 1
        self.spec_token += 1
        self.original_envelope = None
        self.spec = None

    def load_recording(self, path: str, channel: str, params: dict) -> int:
        """Start background decode of playback audio and its unfiltered display envelope."""
        self.audio_token += 1
        token = self.audio_token
        self.original_envelope = None
        self.spec = None
        self.spec_token += 1

        def work() -> None:
            try:
                sig, sr = load_playback_audio(path, channel)
                self._raw_audio_loaded.emit(token, (sig, sr, params))
            except Exception as exc:  # noqa: BLE001
                self._raw_audio_error.emit(token, str(exc))
                return
            try:
                smooth_ms = EngineConfig.from_dict(params).signal.envelope_smooth_window_ms
                envelope = original_audio_envelope(sig, sr, float(smooth_ms))
                self._raw_envelope_loaded.emit(token, envelope)
            except Exception as exc:  # noqa: BLE001
                self._raw_envelope_error.emit(token, str(exc))

        threading.Thread(target=work, daemon=True).start()
        return token

    def load_filtered(self, token: int, samples, sample_rate: int, params: dict) -> None:
        """Compute bandpassed playback audio on a daemon thread for the active *token*."""
        def work() -> None:
            sig_cfg = EngineConfig.from_dict(params).signal
            self._raw_filtered_loaded.emit(token, pcg_audio.bandpassed(samples, sample_rate, sig_cfg))

        threading.Thread(target=work, daemon=True).start()

    def request_spectrogram(self, samples, sample_rate: int) -> None:
        """Compute the display spectrogram asynchronously; replaces any prior in-flight request."""
        if samples is None:
            return
        self.spec_token += 1
        token = self.spec_token

        def work() -> None:
            self._raw_spec_loaded.emit(token, spectrogram(samples, sample_rate))

        threading.Thread(target=work, daemon=True).start()

    def drop_spectrogram(self) -> None:
        """Cancel any in-flight spectrogram and release the cached dB array."""
        self.spec_token += 1
        self.spec = None

    def accept_envelope(self, token: int, payload) -> Optional[Trace]:
        """Validate *token* and store the unfiltered display envelope; returns the Trace or None if stale."""
        if token != self.audio_token:
            return None
        dt, y = payload
        trace = Trace(ORIGINAL_ENVELOPE, theme.DISPLAY, "signal", KIND_LINE, x=[], y=y, dt=dt)
        self.original_envelope = trace
        return trace

    # ── Token-checked main-thread slots ──────────────────────────────────
    def _on_audio_loaded(self, token: int, payload) -> None:
        if token != self.audio_token:
            return
        sig, sr, params = payload
        self.spec = None
        self.spec_token += 1
        self.audio_ready.emit(sig, sr, params)
        self.load_filtered(token, sig, sr, params)

    def _on_filtered_loaded(self, token: int, filt) -> None:
        if token == self.audio_token:
            self.filtered_ready.emit(filt)

    def _on_envelope_loaded(self, token: int, payload) -> None:
        trace = self.accept_envelope(token, payload)
        if trace is not None:
            self.envelope_ready.emit(trace)

    def _on_audio_error(self, token: int, message: str) -> None:
        if token == self.audio_token:
            self.audio_failed.emit(message)

    def _on_envelope_error(self, token: int, message: str) -> None:
        if token == self.audio_token:
            self.envelope_failed.emit(message)

    def _on_spec_loaded(self, token: int, payload) -> None:
        if token != self.spec_token:
            return
        self.spec = payload
        self.spectrogram_ready.emit(payload)
