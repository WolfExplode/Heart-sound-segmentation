"""pcg query: machine-readable heart rate per Recording, and WFDB heart sound input."""
from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, annotation, audio, batch, cli, query
from tests.test_engine_core import make_synthetic_pcg


def _wav(path, bpm=75.0, seconds=16.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    sig, _ = make_synthetic_pcg(seconds, bpm=bpm, sample_rate=2000)
    sf.write(str(path), sig.samples, sig.sample_rate)
    return path


def _annotate(path, bpm, seconds=16.0):
    spans = ()
    for t in np.arange(0.5, seconds - 0.5, 60.0 / bpm):
        spans = annotation.place_sound(spans, annotation.S1, float(t), 0.08, seconds)
    fp = audio.fingerprint(path)
    annotation.save(annotation.Annotation(fp, seconds, path.name, spans), annotation.sidecar_path(path))


def _run(capsys, lib, *args):
    code = cli.main(["--library", str(lib), "query", *map(str, args)])
    return code, capsys.readouterr()


def test_query_analyzes_missing_recordings_and_prints_only_json(tmp_path, capsys):
    rec = _wav(tmp_path / "in" / "exercise.wav")
    code, out = _run(capsys, tmp_path / "lib", tmp_path / "in")
    doc = json.loads(out.out)
    assert code == 0 and doc["counts"]["not_analyzed"] == 1
    assert doc["recordings"][0]["max_bpm"] is None

    code, out = _run(capsys, tmp_path / "lib", tmp_path / "in", "--analyze")
    doc = json.loads(out.out)
    [r] = doc["recordings"]
    assert code == 0 and "analyzed 1" in out.err
    assert tuple(r) == query.FIELDS and doc["schema_version"] == query.SCHEMA_VERSION
    assert r["path"] == rec.as_posix() and r["status"] == "ok" and r["source"] == "analysis"
    assert r["stale"] is False and abs(r["max_bpm"] - 75) < 4 and r["min_bpm"] <= r["mean_bpm"] <= r["max_bpm"]


def test_query_prefers_annotation_filters_and_ranks(tmp_path, capsys):
    root = tmp_path / "in"
    for name, bpm in (("Exercise a.wav", 120.0), ("workout/b.wav", 150.0), ("rest.wav", 60.0)):
        # Different lengths, so that no two recordings have the same audio.
        _annotate(_wav(root / name, bpm=bpm, seconds=16.0 + bpm / 100), bpm)
    code, out = _run(capsys, tmp_path / "lib", root, "--match", "EXERC", "--match", "workout", "--top", 1)
    doc = json.loads(out.out)
    assert code == 0 and doc["counts"]["found"] == 2
    [top] = doc["recordings"]
    assert top["path"].endswith("workout/b.wav") and top["source"] == "annotation"
    assert top["max_bpm"] == pytest.approx(150, abs=1)

    _, out = _run(capsys, tmp_path / "lib", root, "--format", "csv")
    rows = list(csv.DictReader(io.StringIO(out.out)))
    assert len(rows) == 3 and tuple(rows[0]) == query.FIELDS


def test_match_ignores_folders_above_the_given_one(tmp_path):
    _wav(tmp_path / "exercise" / "rest.wav")
    assert query.select([str(tmp_path / "exercise")], ["exercise"]) == []


def test_bpm_stats_window_and_gaps():
    t = np.array([0.0, 10.0, 11.0, 20.0, 30.0])
    y = np.array([100.0, 100.0, np.nan, 180.0, 60.0])
    s = query.bpm_stats(t, y, 0.0, 30.0)
    assert s["max_bpm"] == 180 and s["max_bpm_time_sec"] == 20 and s["bpm_coverage"] == pytest.approx(2 / 3, abs=0.01)
    assert query.bpm_stats(t, y, 0.0, 10.0)["max_bpm"] == 100
    assert query.bpm_stats(t, y, 40.0, 50.0) == {**dict.fromkeys(s), "bpm_coverage": 0.0}


def test_query_keeps_good_results_when_one_file_is_unreadable(tmp_path, capsys):
    good = _wav(tmp_path / "in" / "good.wav")
    _annotate(good, 75.0)
    (tmp_path / "in" / "bad.wav").write_bytes(b"not audio")
    code, out = _run(capsys, tmp_path / "lib", tmp_path / "in", "-j", 2)
    by_status = {r["status"]: r for r in json.loads(out.out)["recordings"]}
    assert code == 1 and by_status["error"]["error"] and by_status["ok"]["max_bpm"]


def test_bad_arguments_exit_without_output_or_window(tmp_path, capsys):
    code, out = _run(capsys, tmp_path / "lib", tmp_path / "missing")
    assert code == 2 and out.out == "" and "no such file" in out.err
    code, out = _run(capsys, tmp_path / "lib", tmp_path, "--match", "(")
    assert code == 2 and out.out == ""
    with pytest.raises(SystemExit) as stop:
        cli.main(["analyse", str(tmp_path)])
    assert stop.value.code == 2


@pytest.mark.parametrize("options", [
    ("--top", 0), ("--top", -1), ("--from", 100, "--to", 50), ("--from", 5, "--to", 5), ("--from", -5), ("--from", "nan"),
])
def test_impossible_top_or_window_is_a_bad_argument(tmp_path, capsys, options):
    code, out = _run(capsys, tmp_path / "lib", tmp_path, *options)
    assert code == 2 and out.out == "" and "error: --" in out.err


def test_selecting_nothing_warns_but_still_prints_a_document(tmp_path, capsys, monkeypatch):
    _wav(tmp_path / "in" / "rest.wav")
    code, out = _run(capsys, tmp_path / "lib", tmp_path / "in", "--match", "exercise")
    assert code == 0 and json.loads(out.out)["counts"]["found"] == 0 and "no recordings selected" in out.err
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code, out = _run(capsys, tmp_path / "lib", "-")
    assert code == 0 and json.loads(out.out)["recordings"] == [] and "no recordings selected" in out.err


@pytest.mark.parametrize("fmt, dtype", [("16", "<i2"), ("32", "<i4")])
def test_wfdb_heart_sound_is_a_recording(tmp_path, fmt, dtype):
    sig, _ = make_synthetic_pcg(16.0, bpm=75.0, sample_rate=2000)
    pcg = (sig.samples / np.abs(sig.samples).max() * 9000 + 500).astype(dtype)
    pcg[100] = np.iinfo(np.dtype(dtype)).min  # a lost sample
    np.stack([np.zeros_like(pcg), pcg], axis=1).tofile(tmp_path / "r1.dat")
    header = tmp_path / "r1.hea"
    header.write_text(f"r1 2 2000 {len(pcg)}\nr1.dat {fmt} 1/mV 0 0 0 0 0 ECG\nr1.dat {fmt} 1/mV 0 0 0 0 0 PCG\n")
    (tmp_path / "ecg_only.hea").write_text(f"r1 1 2000 {len(pcg)}\nr1.dat {fmt} 1/mV 0 0 0 0 0 ECG\n")
    assert batch.collect([tmp_path]) == [header]

    decoded = audio.load(header)
    assert decoded.sample_rate == 2000 and decoded.samples.shape == (len(pcg), 1)
    assert decoded.samples[100, 0] == 0 and np.abs(decoded.samples).max() == pytest.approx(1.0)
    lib = analysis.Library(tmp_path / "lib")
    [r] = query.query([header], lib, analyze=True)
    assert r["status"] == "ok" and abs(r["mean_bpm"] - 75) < 3
    assert batch.rename_with_bpm(header, {"start_bpm": 1, "min_bpm": 1, "max_bpm": 1})[0] is None


def test_figures_from_a_mostly_doubtful_curve_come_with_a_warning(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pcg.present import Trace

    t = np.arange(0.0, 10.0, 0.05)

    def record(share):
        solid, doubt = np.where(t < 10 * share, 100.0, np.nan), np.where(t < 10 * share, np.nan, 140.0)
        traces = {"BPM": Trace("BPM", "Result", "bpm", "line", t, solid),
                  "Uncertain BPM": Trace("Uncertain BPM", "Result", "bpm", "line", t, doubt)}
        saved = SimpleNamespace(trace=traces.get, summary={}, channel="mixed", duration_sec=10.0,
                                is_stale=False, compare_cuts=lambda cuts: None)
        monkeypatch.setattr(query, "find_analysis", lambda lib, fp: "x")
        monkeypatch.setattr(query.analysis, "load", lambda path: saved)
        monkeypatch.setattr(query.analysis, "stale_reasons", lambda *a: [])
        lib = SimpleNamespace(fingerprints=SimpleNamespace(get=lambda path: "fp"))
        return query._Reader(lib, "analysis", 0.0, None).read(tmp_path / "a.wav")

    mostly_sure, mostly_doubtful = record(0.9), record(0.2)
    assert mostly_sure["max_bpm"] == 100 and not mostly_sure["warnings"]
    assert mostly_doubtful["max_bpm"] == 140 and "doubts most" in mostly_doubtful["warnings"][0]
