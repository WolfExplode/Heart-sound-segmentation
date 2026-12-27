"""A cut splits a recording: nothing is detected, smoothed or measured across it."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, annotation as an, batch, cli, export
from pcg.engine import AudioSignal, run_analysis
from pcg.engine.metrics import calculate_hrv, calculate_metrics
from pcg.engine.signal import condition_pieces, join_pieces
from pcg.trend import LEVEL, bpm_peak, bpm_trend

RATE = 2000


def heart(seconds: float, rr: float, first: float = 0.4) -> np.ndarray:
    times = np.arange(int(seconds * RATE)) / RATE
    out = 0.002 * np.random.default_rng(0).standard_normal(len(times))
    for s1 in np.arange(first, seconds, rr):
        for center, frequency, amplitude in ((s1, 65, 0.8), (s1 + 0.3 * rr**0.5, 110, 0.5)):
            near = times - center
            out += amplitude * np.exp(-0.5 * (near / 0.02) ** 2) * np.sin(2 * np.pi * frequency * near)
    return out.astype(np.float32)


# The first part ends halfway through a cycle, 0.1 s after an S1.
FIRST, SECOND = heart(20.1, 0.8), heart(20, 0.5, first=0.2)
CUT = len(FIRST) / RATE
JOINED = np.concatenate([FIRST, SECOND])


@pytest.fixture(scope="module")
def result():
    return run_analysis(AudioSignal(JOINED, RATE), cuts=[CUT])


def test_each_piece_is_analyzed_like_a_recording_of_its_own(result):
    a, b = (run_analysis(AudioSignal(x, RATE)) for x in (FIRST, SECOND))
    at = int(round(CUT * a.sample_rate))
    assert result.signal.cuts == (pytest.approx(CUT),)
    assert result.s1_peaks.tolist() == [*a.s1_peaks, *(b.s1_peaks + at)]
    assert len(result.signal.envelope) == result.detection.timeline.n_samples == at + b.signal.n_samples
    assert not any(s.start < at < s.end for s in result.timeline.spans)
    assert set(result.attributions) >= set(result.s1_peaks.tolist())
    assert not result.defects


def test_no_figure_crosses_the_cut(result):
    m = result.metrics
    near = np.abs(m.bpm_times - CUT) < 0.06
    assert np.isnan(m.full_bpm[near]).any()
    assert np.nanmax(np.abs(m.full_bpm[m.bpm_times < CUT] - 75)) < 2
    assert np.nanmax(np.abs(m.full_bpm[m.bpm_times > CUT + 0.05] - 120)) < 2
    assert len(m.rr_sec) == len(m.rr_used) == len(m.rr_times) == len(result.s1_peaks) - 2
    assert m.hrv_summary["sdnn_ms"] < 10  # mixing the two heart rates would give about 150


@pytest.mark.parametrize("cuts", [
    [0.0], [-1.0, 99.0], [0.05, 40.09], [CUT, CUT + 0.02], [10.0, 10.3, 10.6], [5.0033, 20.0077]])
def test_awkward_cuts_keep_the_clock(cuts):
    audio = AudioSignal(JOINED, RATE)
    pieces = condition_pieces(audio, cuts)
    joined, plain = join_pieces(pieces), condition_pieces(audio, ())[0]
    assert joined.n_samples == plain.n_samples and len(joined.spectrogram) == len(plain.spectrogram)
    assert len(joined.noise_floor) == len(joined.analysis_audio) == joined.n_samples
    assert run_analysis(audio, cuts=cuts).ok


def test_a_skipped_start_keeps_cuts_on_the_recordings_clock():
    res = run_analysis(AudioSignal(JOINED, RATE), {"signal.analysis_start_sec": 5.0}, cuts=[3.0, CUT])
    assert res.signal.cuts == (pytest.approx(CUT - 5.0),)


def test_hrv_averages_the_pieces():
    rng = np.random.default_rng(1)
    a = np.cumsum(0.8 + 0.02 * rng.standard_normal(100))
    b = np.cumsum(0.5 + 0.01 * rng.standard_normal(100)) + a[-1] + 0.7
    cut = a[-1] + 0.5
    each = [calculate_hrv(x)[2] for x in (a, b)]
    windowed, _, both = calculate_hrv(np.r_[a, b], cuts=[cut])
    for key in ("sdnn_ms", "rmssd_ms", "mean_rr_ms"):
        assert both[key] == pytest.approx(np.mean([x[key] for x in each]), rel=1e-6)
    assert np.isnan(windowed.sdnn).sum() == 1  # breaks the line between the pieces


def test_doubt_does_not_spread_across_a_cut():
    peaks = np.arange(60) * 600
    support = np.where(np.arange(59) < 30, 0.3, 1.0)
    m = calculate_metrics(peaks, 600, 60.0, support=support, cuts=[30.5])
    after = m.bpm_times > 30.6
    assert not np.isfinite(m.uncertain_bpm[after]).any()


def test_trend_and_peak_stop_at_a_cut():
    t = np.arange(0.0, 400.0)
    bpm = np.where(t < 200, 80.0, 150.0)
    assert any(s.trend != LEVEL for s in bpm_trend(t, bpm))
    segments = bpm_trend(t, bpm, cuts=[200.0])
    assert [s.trend for s in segments] == [LEVEL, LEVEL] and not any(s.start < 200 < s.end for s in segments)
    climb = np.where(t < 200, 80 + t / 4, 90.0)
    peak = bpm_peak(t, climb, cuts=[200.0])
    assert peak.reaches(10) and not peak.reaches(300)


def _labels() -> an.Spans:
    beats = np.r_[np.arange(0.4, 20, 0.8), CUT + np.arange(0.2, 20, 0.5)]
    return tuple(an.Span("S1", t - 0.04, t + 0.04) for t in beats)


def test_annotation_curves_and_intervals_stop_at_a_cut():
    spans = _labels()
    t, instant, smooth = export.annotation_bpm_series(spans, cuts=[CUT])
    assert t[np.isnan(smooth)].tolist() == [CUT] and np.isnan(instant).sum() == 1
    assert np.nanmax(np.abs(smooth[t < CUT] - 75)) < 0.1 and np.nanmax(np.abs(smooth[t > CUT] - 120)) < 0.1
    assert export.annotation_hrv(spans, cuts=[CUT])["sdnn_ms"] < 0.01
    s1 = (an.Span("S2", 1, 1.1), an.Span("S1", 2, 2.1))
    assert len(an.derived_states(s1)) == 3 and len(an.derived_states(s1, [1.5])) == 2


def test_toggle_and_file_round_trip(tmp_path):
    cuts = an.toggle_cut(an.toggle_cut((), 5.12345, 10), 2.0, 10)
    assert cuts == (2.0, 5.123)
    assert an.toggle_cut(cuts, 5.2, 10, reach=0.1) == (2.0,)
    assert an.toggle_cut((), 0.0, 10) == () == an.toggle_cut((), 10.0, 10)
    ann = an.Annotation("fp", 10, "rec.wav", (an.Span("S1", 1, 1.1),), cuts)
    assert an.from_json(an.to_json(ann)) == ann
    assert "cuts" not in an.to_json(an.Annotation("fp", 10, "rec.wav"))


def test_running_the_file_again_reads_the_cuts(tmp_path, capsys):
    wav = tmp_path / "rec.wav"
    sf.write(wav, JOINED, RATE)
    lib = analysis.Library(tmp_path / "library")
    fp = lib.fingerprints.get(wav)

    def analyze() -> analysis.Analysis:
        done = batch.run([batch.Job(str(wav))], batch.RunSettings(), lib)[0]
        assert done.ok, done.error
        return cli.open_latest(str(wav), lib)

    first = analyze()
    assert first.cuts == () and not first.is_stale
    an.save(an.Annotation(fp, len(JOINED) / RATE, wav.name, (), (CUT,)), an.sidecar_path(wav))
    assert cli.open_latest(str(wav), lib).stale_reasons == [analysis.CUTS_CHANGED]
    again = analyze()
    assert again.cuts == (CUT,) and not again.is_stale
    assert not np.any((again.states.start < CUT - 0.006) & (again.states.end > CUT + 0.006))

    assert cli.main(["reanalyze-range", str(wav), "--from", "18", "--to", "22"]) == 0
    spans = json.loads(capsys.readouterr().out)["spans"]
    assert spans and not any(s["start"] < CUT - 0.006 and s["end"] > CUT + 0.006 for s in spans)


def test_c_key_marks_a_cut_and_rerun_uses_it(tmp_path, monkeypatch):
    from PySide6 import QtCore, QtTest, QtWidgets

    from pcg.app.state import Settings
    from pcg.app.workspace import Workspace

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    lib = analysis.Library(tmp_path / "library")
    wav = tmp_path / "rec.wav"
    sf.write(wav, JOINED, RATE)
    batch.run([batch.Job(str(wav))], batch.RunSettings(), lib)
    ws = Workspace(settings, lib)
    monkeypatch.setattr(ws, "_load_audio", lambda: None)
    ws.resize(1200, 800)
    ws.show()
    ws.activateWindow()
    ws.open_recording(str(wav))
    ws.setFocus()
    app.processEvents()
    monkeypatch.setattr(type(ws.player), "position", property(lambda self: 20.1))
    drafted = ws.doc.spans

    QtTest.QTest.keyClick(ws, QtCore.Qt.Key.Key_C)
    assert ws.doc.cuts == (20.1,) and ws.doc.dirty
    assert ws.analysis.is_stale and not ws.stale_badge.isHidden()
    assert len(ws.renderer._cut_lines) == len(ws.lanes) + 1
    ws.undo()
    assert ws.doc.cuts == () and not ws.analysis.is_stale and not ws.renderer._cut_lines
    ws.redo()
    ws.toggle_cut()
    assert ws.doc.cuts == ()
    ws.toggle_cut()

    starts = []
    monkeypatch.setattr(ws.worker, "start", lambda *args, **kwargs: starts.append(kwargs))
    ws.rerun()
    assert starts[0]["cuts"] == (20.1,)
    done = batch.run([batch.Job(str(wav), cuts=starts[0]["cuts"])], batch.RunSettings(), lib)[0]
    ws.refresh_analysis(str(wav), done.analyses)
    assert not ws.analysis.is_stale
    assert ws.doc.cuts == (20.1,)
    assert ws.doc.spans == ws.algo_spans != drafted  # the untouched draft follows the new Analysis
    assert ws.save_annotation() and an.load(an.sidecar_path(wav)).cuts == (20.1,)
    ws.shutdown()
    ws.close()
