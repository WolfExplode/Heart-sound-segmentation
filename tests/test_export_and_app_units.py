"""Unit tests for pcg.export, Workspace subsystems (RecordingMedia, CursorReadout), RunScreen stderr routing, and vectorized smoothing."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtCore, QtWidgets

from pcg import annotation as an
from pcg import export
from pcg.app.media_loader import ORIGINAL_ENVELOPE, RecordingMedia
from pcg.app.readout import CursorReadout
from pcg.app.run_screen import classify_stderr_line
from pcg.engine.math_utils import gaussian_kernel_smooth
from pcg.present import Trace


def test_export_resolve_and_write_bpm_csv(tmp_path):
    t = np.array([1.0, 2.0, 3.0, 4.0])
    bpm = np.array([80.0, np.nan, 90.0, 100.0])
    trace = Trace("BPM", "Result", "bpm", "line", x=t, y=bpm)
    fake_analysis = SimpleNamespace(
        trace=lambda name: trace if name == "BPM" else None,
        params={},
    )

    rt, rb, hdr = export.resolve_bpm_series(fake_analysis, source="analysis")
    assert hdr == "bpm"
    np.testing.assert_allclose(rt, t)
    np.testing.assert_allclose(rb, bpm, equal_nan=True)

    out_csv = tmp_path / "out.csv"
    export.write_bpm_csv(out_csv, rt, rb, hdr, time_format="both", t_range=(1.5, 4.0))
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "time_sec,time,bpm"
    assert len(lines) == 3  # NaN at 2.0 and point at 1.0 excluded
    assert lines[1].startswith("3.000,") and lines[1].endswith(",90.000")
    assert lines[2].startswith("4.000,") and lines[2].endswith(",100.000")


def test_export_annotation_bpm_series_and_summary_text():
    spans = tuple(an.Span("S1", float(i), float(i) + 0.05) for i in range(1, 8))
    t, inst, smooth = export.annotation_bpm_series(spans)
    assert len(t) == len(inst) == len(smooth) == 6
    np.testing.assert_allclose(inst, 60.0, atol=1e-6)
    np.testing.assert_allclose(smooth, 60.0, atol=1e-6)

    fake_analysis = SimpleNamespace(
        recording_name="sample.wav",
        fingerprint="deadbeef",
        channel="mixed",
        algorithm_used="learned",
        algorithm_switch_reason=None,
        duration_sec=12.5,
        summary={"bpm": {"start_bpm": 72.0, "min_bpm": 68.0, "max_bpm": 78.0}, "hrv": {"avg_bpm": 72.5}, "gate": {"failed": False}},
        defects=[],
    )
    txt = export.summary_text(fake_analysis)
    assert "Recording: sample.wav" in txt
    assert "BPM: start 72.0, range 68.0–78.0" in txt
    assert "Plausibility gate: passed" in txt
    assert "Defects: 0" in txt


def test_classify_stderr_line_routing():
    assert classify_stderr_line("INFO pcg.engine.pipeline: stage done", False) == (False, True, False)
    assert classify_stderr_line("WARNING root: gate flagged", False) == (True, True, False)
    assert classify_stderr_line("INFO third_party: noisy info", False) == (False, False, False)
    assert classify_stderr_line("WARNING third_party: warn", False) == (True, False, False)
    # Multi-line Python warning suppressed in verbose console until unindented line arrives
    assert classify_stderr_line("foo.py:10: UserWarning: deprecated", False) == (True, False, True)
    assert classify_stderr_line("    old_call()", True) == (True, False, True)
    assert classify_stderr_line("Traceback (most recent call last):", True) == (True, True, False)


def test_recording_media_token_filtering():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    media = RecordingMedia()
    media.audio_token = 5
    stale = media.accept_envelope(4, (0.005, np.ones(10, np.float32)))
    assert stale is None
    assert media.original_envelope is None

    fresh = media.accept_envelope(5, (0.005, np.full(10, 0.25, np.float32)))
    assert fresh is not None
    assert fresh.name == ORIGINAL_ENVELOPE
    assert media.original_envelope is fresh

    media.clear()
    assert media.audio_token == 6
    assert media.original_envelope is None


def test_cursor_readout_clamps_inside_viewport():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    parent.resize(200, 120)
    parent.show()
    readout = CursorReadout(parent)
    readout.show_at(QtCore.QPoint(195, 115), "142.5 BPM")
    app.processEvents()
    assert readout.isVisible()
    assert parent.rect().contains(readout.geometry())
    parent.close()


def test_vectorized_gaussian_kernel_smooth_matches_scalar_reference():
    rng = np.random.default_rng(42)
    t_data = np.sort(rng.uniform(0.0, 120.0, size=250))
    y_data = 70.0 + 30.0 * np.sin(t_data / 15.0) + rng.normal(scale=2.0, size=250)
    t_evals = np.linspace(0.0, 120.0, 400)
    sigma = 2.5

    expected = np.empty(len(t_evals), dtype=np.float64)
    for i, t in enumerate(t_evals):
        d = (t_data - float(t)) / sigma
        w = np.exp(-0.5 * d * d)
        ws = float(np.sum(w))
        expected[i] = float(np.mean(y_data)) if ws <= 1e-12 else float(np.dot(w, y_data) / ws)

    actual = gaussian_kernel_smooth(t_evals, t_data, y_data, sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    # Also verify degenerate sigma=0 and far-away weight fallback
    np.testing.assert_allclose(
        gaussian_kernel_smooth(np.array([1000.0]), np.array([0.0, 1.0]), np.array([60.0, 80.0]), 0.1),
        [70.0],
        atol=1e-12,
    )
    assert gaussian_kernel_smooth(np.array([1.0]), np.array([]), np.array([]), 1.0).tolist() == [0.0]
