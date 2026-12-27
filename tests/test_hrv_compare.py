"""pcg compare-hrv: HRV of rises, falls and plateaus at the same heart rate."""
from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, annotation, audio, cli, hrv_compare as hc, recording_metadata
from pcg.engine import EngineConfig
from pcg.trend import FALLING, LEVEL, PLATEAU, RISING, TrendMark, TrendSegment
from tests.test_engine_core import make_synthetic_pcg

CFG = EngineConfig().metrics


def _windows(bpm, ms, noise=0.5):
    bpm = np.asarray(bpm, dtype=float)
    ones = np.ones(len(bpm))
    return hc._Windows(np.arange(len(bpm)) * 1.0, np.arange(len(bpm)) + 20.0, bpm, ms * ones, noise * ones)


def test_only_shared_heart_rates_are_compared():
    # The fall starts at 160 BPM with 2 ms and reaches the plateau's 122 BPM with 8 ms.
    fall = _windows([160] * 10 + [122] * 4, np.r_[[2.0] * 10, [8.0] * 4])
    out = hc.compare(fall, _windows([122] * 6, 10.0))
    assert out["result"] == "ok" and out["change_pct"] == pytest.approx(25.0)
    assert (out["matched_bpm_from"], out["matched_bpm_to"], out["a_windows"], out["b_windows"]) == (120, 125, 4, 6)
    assert out["warnings"] == [] and out["change_pct_without_noise"] == pytest.approx(25, abs=0.5)

    one_jump = _windows([122] * 6, np.r_[[10.0] * 5, 80.0])
    assert hc.compare(fall, one_jump)["change_pct"] == pytest.approx(25.0)


def test_comparisons_that_mean_nothing_say_so():
    steady = _windows([100] * 6, 10.0)
    assert hc.compare(steady, _windows([140] * 6, 5.0))["result"] == "no_shared_bpm"
    assert hc.compare(steady, _windows([100] * 6, np.nan))["result"] == "too_few_clean_beats_in_b"
    assert hc.compare(_windows([], 1.0), _windows([100], 1.0))["result"] == "too_few_clean_beats_in_both"
    assert "no more variability" in hc.compare(steady, _windows([100] * 6, 8.0, noise=8.0))["warnings"][0]
    noisier = hc.compare(steady, _windows([100] * 6, 11.0, noise=6.0))
    assert noisier["change_pct"] > 0 > noisier["change_pct_without_noise"]
    assert noisier["warnings"] == ["timing noise could explain the change"]


def test_a_steady_change_of_heart_rate_is_not_variability():
    rng = np.random.default_rng(1)
    n = 400
    wander = 0.004 * rng.standard_normal(n)
    out = []
    for drift in (0.0, 0.0008):  # the second one falls from 150 to 83 BPM
        times = np.r_[0.0, np.cumsum(0.4 + drift * np.arange(n) + wander)]
        out.append(hc.sliding(times, np.ones(n, dtype=bool), np.full(n + 1, 1e-4), CFG))
    for measure in hc.MEASURES:
        still, falling = (np.median(w[measure].value) for w in out)
        assert falling == pytest.approx(still, rel=0.03)
    mistimed = hc.sliding(times, np.ones(n, dtype=bool), np.full(n + 1, np.inf), CFG)
    assert np.isnan(mistimed["rmssd"].value).all() and np.isfinite(mistimed["sdnn"].value).all()
    t, y = hc.curves(mistimed, [100.0])["sdnn"]
    assert np.all(np.diff(t) >= 0) and np.isnan(y[t == 100.0]).any()


def test_pairs():
    def seg(trend, start, by_hand=False):
        return TrendSegment(start, start + 100, trend, 0, 0, by_hand)

    efforts = [seg(PLATEAU, 0, True), seg(RISING, 100), seg(LEVEL, 200), seg(FALLING, 300), seg(LEVEL, 400),
               seg(PLATEAU, 500, True), seg(LEVEL, 600), seg(PLATEAU, 700, True)]
    found = [(kind, a.start, b.start) for kind, a, b in hc.pairs(efforts)]
    assert found == [(hc.RISE_FALL, 100, 300), (hc.FALL_PLATEAU, 300, 500), (hc.ACROSS_EFFORT, 0, 500),
                     (hc.ACROSS_EFFORT, 0, 700), (hc.EARLY_LATE, 500, 700)]
    # The automatic level part stands in for a plateau, but not where a person cleared the shading.
    assert [k for k, *_ in hc.pairs([seg(FALLING, 0), seg(LEVEL, 100)])] == [hc.FALL_PLATEAU]
    assert not list(hc.pairs([seg(FALLING, 0), seg(LEVEL, 100, True)]))
    assert not list(hc.pairs([seg(LEVEL, 0)]))


def test_command_uses_labels_and_hand_marks(tmp_path, capsys):
    rec = tmp_path / "in" / "workout.wav"
    rec.parent.mkdir()
    sig, _ = make_synthetic_pcg(120.0, bpm=120.0, sample_rate=2000)
    sf.write(str(rec), sig.samples, sig.sample_rate)
    lib = tmp_path / "lib"

    def run(*args):
        code = cli.main(["--library", str(lib), "compare-hrv", str(rec.parent), *args])
        return code, capsys.readouterr().out

    code, out = run()
    assert code == 0 and json.loads(out)["counts"]["not_analyzed"] == 1

    spans = ()
    for t in np.arange(0.5, 119.0, 0.5):
        spans = annotation.place_sound(spans, annotation.S1, float(t), 0.08, 120.0)
    fp = audio.fingerprint(rec)
    side = annotation.sidecar_path(rec)
    annotation.save(annotation.Annotation(fp, 120.0, rec.name, spans), side)
    assert json.loads(run()[1])["counts"]["no_segments"] == 1

    data = recording_metadata.load(lib, fp)
    recording_metadata.set_trend_marks(data, (TrendMark(1, 55, FALLING), TrendMark(57, 118, PLATEAU)))
    recording_metadata.save(lib, fp, data)
    before = side.read_bytes(), recording_metadata.metadata_path(lib, fp).read_bytes()
    code, out = run()
    doc = json.loads(out)
    [r] = doc["recordings"]
    assert code == 0 and r["status"] == "ok" and r["source"] == "annotation"
    assert [(c["kind"], c["measure"]) for c in r["comparisons"]] == [(hc.FALL_PLATEAU, m) for m in hc.MEASURES]
    assert all(tuple(c) == hc.COMPARISON_FIELDS and c["b_by_hand"] for c in r["comparisons"])
    sdnn = r["comparisons"][1]
    assert sdnn["result"] == "ok" and sdnn["a_bpm"] == sdnn["b_bpm"] == pytest.approx(120, abs=1)
    assert next(s for s in doc["summary"] if s["comparisons"] and s["measure"] == "sdnn")["recordings"] == 1
    assert before == (side.read_bytes(), recording_metadata.metadata_path(lib, fp).read_bytes())
    rows = list(csv.DictReader(io.StringIO(run("--format", "csv")[1])))
    assert len(rows) == 2 and rows[0]["path"] == rec.as_posix()


def test_beats_of_an_analysis_skip_the_interval_across_a_cut():
    class Stub:
        def trace(self, name):
            t, rr = np.array([1.0, 1.5, 9.0, 9.5]), np.full(4, 0.5)
            keep = slice(None) if name == hc.RR_ALL else slice(1, None)
            return analysis.Trace(name, "Result", "intervals", "points", t[keep], rr[keep])

    times, trusted = hc.analysis_beats(Stub())
    assert times.tolist() == [0.5, 1.0, 1.5, 8.5, 9.0, 9.5]
    assert trusted.tolist() == [False, True, False, True, True]
