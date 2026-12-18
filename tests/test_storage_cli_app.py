"""Integration tests for audio decoding, storage, presentation, export, CLI, and Qt app."""
from __future__ import annotations

import os
from pathlib import Path

import soundfile as sf

from pcg import analysis, annotation, audio, cli, context, reanalysis
from pcg.engine import EngineConfig, run_analysis
from pcg.present import collect_traces, compute_gap_diagnostics, explain_timeline, format_beat_reasoning
from tests.test_engine_core import make_synthetic_pcg


def _write_wav(path: Path, duration_sec: float = 15.0, bpm: float = 76.0) -> Path:
    sig, _ = make_synthetic_pcg(duration_sec, bpm=bpm, sample_rate=2000)
    sf.write(str(path), sig.samples, sig.sample_rate)
    return path


def test_audio_decode_fingerprint_and_range(tmp_path):
    wav = _write_wav(tmp_path / "rec.wav", 10.0)
    fp1 = audio.fingerprint(wav)
    renamed = wav.rename(tmp_path / "renamed [76,72-80bpm].wav")
    assert audio.fingerprint(renamed) == fp1
    chunk, offset = audio.load_range(renamed, 2.0, 5.0)
    assert abs(offset - 2.0) < 0.01
    assert abs(chunk.duration_sec - 3.0) < 0.02


def test_annotation_edits_round_trip_and_disagreements(tmp_path):
    spans = ()
    spans = annotation.place_sound(spans, annotation.S1, 1.0, 0.08, 10.0)
    spans = annotation.place_sound(spans, annotation.S2, 1.3, 0.08, 10.0)
    spans = annotation.paint_noisy(spans, 2.0, 3.0, 10.0)
    ann = annotation.Annotation("fp123", 10.0, "rec.wav", spans)
    target = tmp_path / "rec.annotation.json"
    annotation.save(ann, target)
    loaded = annotation.load(target)
    assert loaded == ann

    algo = annotation.place_sound((), annotation.S2, 1.0, 0.08, 10.0)
    dis = annotation.disagreements(loaded.spans, algo)
    assert any(d.kind == "swapped" for d in dis)


def test_analysis_save_load_present_export_and_cli(tmp_path, capsys):
    wav = _write_wav(tmp_path / "sample.wav", 16.0, bpm=75.0)
    lib_dir = tmp_path / "lib"

    # Run via CLI analyze
    rc = cli.main(["--library", str(lib_dir), "analyze", str(wav)])
    assert rc == 0
    lib = analysis.Library(lib_dir)
    fp = lib.fingerprints.get(wav)
    saved_path = lib.latest(fp)
    assert saved_path is not None

    a = lib.open(saved_path)
    assert not a.is_stale
    assert a.trace("BPM") is not None
    assert a.trace("Algorithm envelope") is not None
    assert len(a.states) > 0
    assert len(a.peaks) > 0

    # Inspect text dump
    txt = context.window_text(a, 0.0, 10.0, recording_path=str(wav))
    assert "# Window 0.000s - 10.000s" in txt

    # Export CSV & summary via CLI
    csv_path = tmp_path / "bpm.csv"
    sum_path = tmp_path / "summary.txt"
    assert cli.main(["--library", str(lib_dir), "export", str(wav), "--bpm-csv", str(csv_path), "--summary", str(sum_path)]) == 0
    assert csv_path.is_file() and "time_sec,bpm" in csv_path.read_text(encoding="utf-8")
    assert sum_path.is_file() and "Recording: sample.wav" in sum_path.read_text(encoding="utf-8")

    # Selected-range reanalysis
    rr = reanalysis.run_range(wav, 3.0, 8.0, context_sec=3.0)
    assert len(rr.spans) > 0
    assert all(3.0 <= s.start and s.end <= 8.0 for s in rr.spans)
    assert reanalysis.RangeResult.from_dict(rr.to_dict()) == rr


def test_present_layer_formats_numeric_attributions():
    sig, _ = make_synthetic_pcg(14.0, bpm=74.0)
    cfg = EngineConfig(detector="heuristic")
    res = run_analysis(sig, cfg, start_bpm_hint=74.0)
    assert res.ok
    reasons = explain_timeline(res, cfg.timeline)
    assert len(reasons) == len(res.timeline.real_spans())
    for attr in res.attributions.values():
        lines = format_beat_reasoning(attr)
        assert any("Verdict:" in ln for ln in lines)
    gaps = compute_gap_diagnostics(res, timeline_cfg=cfg.timeline, proposal_cfg=cfg.proposals)
    traces = collect_traces(res, cfg, gap_diagnostics=gaps)
    assert any(t.name == "BPM" for t in traces)


def test_qt_workspace_smoke_offscreen(tmp_path):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6 import QtWidgets
    from pcg.app.main import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    wav = _write_wav(tmp_path / "ui_test.wav", 12.0, bpm=75.0)
    lib = analysis.Library(tmp_path / "lib")
    built = analysis.build(wav, fingerprint=lib.fingerprints.get(wav))
    saved = lib.save(built[0])

    win = MainWindow(lib)
    win.workspace.open_recording(str(wav), str(saved))
    app.processEvents()
    assert win.workspace.analysis is not None
    assert win.workspace.doc is not None
    win.workspace.player.stop()
    win.close()
    app.processEvents()


def test_code_fingerprint_tracks_model_weights(tmp_path):
    engine_copy = tmp_path / "engine"
    (engine_copy / "models").mkdir(parents=True)
    (engine_copy / "pipeline.py").write_text("x = 1\n", encoding="utf-8")
    (engine_copy / "config.py").write_text("DEFAULT_CONFIG = None\n", encoding="utf-8")
    (engine_copy / "models" / "m.npz").write_bytes(b"weights-v1")

    fp1 = analysis.code_fingerprint(engine_copy)
    # Editing config.py does not change code_fingerprint (params compared separately)
    (engine_copy / "config.py").write_text("DEFAULT_CONFIG = 123\n", encoding="utf-8")
    assert analysis.code_fingerprint(engine_copy) == fp1
    # Editing .npz model weights DOES change code_fingerprint
    (engine_copy / "models" / "m.npz").write_bytes(b"weights-v2")
    assert analysis.code_fingerprint(engine_copy) != fp1
