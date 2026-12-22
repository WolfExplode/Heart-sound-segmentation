"""Analysis file format, staleness, library, traces and Recording fingerprints (no engine run)."""
import numpy as np
import pytest
import soundfile as sf

from pcg import analysis as A
from pcg import audio as recording
from pcg.engine.defects import Defect
from pcg.present import KIND_LINE, KIND_POINTS, KIND_SPANS, Trace, describe


def _analysis(**over):
    traces = [
        Trace("Env", "Preprocessing", "signal", KIND_LINE, x=[], y=np.arange(10.0), dt=0.5, visible=True),
        Trace("Pts", "Detection", "bpm", KIND_POINTS, x=[1.0, 2.0], y=[60.0, 61.0], text=["a", "b"]),
        Trace("Win", "Timeline", "signal", KIND_SPANS, x=[1.0], x_end=[2.0]),
    ]
    a = A.Analysis(
        fingerprint="f" * 32, channel="mixed", recording_name="r.wav", created="2026-10-01T00:00:00",
        params=A._jsonable(A.effective_config({}).to_dict()), run_settings={},
        code_fingerprint=A.code_fingerprint(), algorithm_used="learned", algorithm_switch_reason=None,
        sample_rate=600, duration_sec=5.0, time_offset_sec=0.0, summary={"bpm": {"min_bpm": 60.0}},
        peaks=A.Peaks(time=np.array([1.0, 1.3]), amp=np.array([2.0, 1.0]), label=["S1 (Paired)", "S2 (Paired)"],
                      state=["S1", "S2"], final_s1=np.array([True, False]), s1_score=np.array([0.9, np.nan]),
                      s2_score=np.array([0.1, np.nan]), noise_score=np.array([0.0, np.nan]),
                      reasoning=[["why → S1"], []]),
        states=A.States(start=np.array([0.95]), end=np.array([1.05]), state=["S1"], source=[""], reasoning=[["r"]]),
        traces=traces, defects=[Defect("overlap", 1.0, 1.1, "x")],
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_historical_analysis_keeps_provenance(tmp_path):
    path = tmp_path / "old.analysis.zip"
    old = _analysis(algorithm_used="springer", algorithm_switch_reason="historical retry",
                    run_settings={"use_springer_algorithm": True})
    A.save(old, path)
    restored = A.load(path)
    assert restored.algorithm_used == "springer"
    assert restored.algorithm_switch_reason == "historical retry"
    assert "use_springer_algorithm" not in A.effective_config(restored.run_settings).to_dict()


def test_round_trip(tmp_path):
    a = _analysis()
    p = tmp_path / "x.analysis.zip"
    A.save(a, p)
    b = A.load(p)
    assert b.summary == a.summary and b.params == a.params and b.defects == a.defects
    assert b.peaks.label == a.peaks.label and b.peaks.reasoning == a.peaks.reasoning
    np.testing.assert_array_equal(b.peaks.final_s1, a.peaks.final_s1)
    np.testing.assert_array_equal(b.states.start, a.states.start)
    env = b.trace("Env")
    assert env.uniform and env.dt == 0.5 and env.visible
    np.testing.assert_allclose(env.times()[-1], 4.5)
    assert b.trace("Pts").text == ["a", "b"]
    np.testing.assert_array_equal(b.trace("Win").x_end, [2.0])


def test_staleness():
    a = _analysis()
    assert A.stale_reasons(a) == []
    cfg = A.current_config_params()
    key = next(k for k, v in cfg.items() if isinstance(v, float) and k != "signal.analysis_start_sec")
    cfg[key] += 1.0
    assert A.stale_reasons(a, config_params=cfg) == [f"parameters changed: {key}"]
    assert A.stale_reasons(a, code_fp="different") == ["engine code or model weights changed"]
    # Run settings are part of the Analysis, not a reason for staleness.
    b = _analysis(run_settings={"analysis_start_sec": 3.0}, params=A._jsonable(A.effective_config({"analysis_start_sec": 3.0}).to_dict()))
    assert A.stale_reasons(b) == []


def test_library_paths_and_latest(tmp_path):
    lib = A.Library(tmp_path)
    a = _analysis()
    p = lib.save(a)
    assert p.name == "f" * 32 + ".analysis.zip"
    assert lib.latest("f" * 32) == p
    assert lib.path_for("f" * 32, "left").name.endswith("-left.analysis.zip")
    assert not lib.open(p).is_stale


def test_trace_shift_window_value():
    t = Trace("u", "g", "signal", KIND_LINE, x=[], y=[0.0, 1.0, 2.0], dt=1.0)
    s = t.shifted(10.0)
    assert s.t0 == 10.0 and s.value_at(11.5) == pytest.approx(1.5)
    assert list(s.window(10.6, 11.2)) == [0, 1, 2]
    p = Trace("p", "g", "bpm", KIND_POINTS, x=[1.0, 2.0, 3.0], y=[1, 2, 3]).shifted(1.0)
    assert list(p.window(2.5, 3.5)) == [1]


def test_trace_validation():
    with pytest.raises(ValueError):
        Trace("bad", "g", "bpm", KIND_POINTS, x=[1.0, 2.0], y=[1.0])
    with pytest.raises(ValueError):
        Trace("bad", "g", "bpm", "weird", x=[], y=[])


def test_describe():
    assert describe({"a": 1.23456, "b": {"c": [1, 2]}}) == ["a: 1.235", "b:", "  c:", "    1, 2"]


def _write(path, data, sr=4000, **kw):
    sf.write(str(path), data, sr, **kw)


def test_fingerprint_survives_rename_and_container_not_edits(tmp_path):
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((8000, 2)) * 3000).astype(np.int16)
    _write(tmp_path / "a.wav", data, subtype="PCM_16")
    _write(tmp_path / "a.flac", data, subtype="PCM_16")
    fp = recording.fingerprint(tmp_path / "a.wav")
    (tmp_path / "a.wav").rename(tmp_path / "a [80,70-90bpm].wav")
    assert recording.fingerprint(tmp_path / "a [80,70-90bpm].wav") == fp
    assert recording.fingerprint(tmp_path / "a.flac") == fp
    _write(tmp_path / "trim.wav", data[10:], subtype="PCM_16")
    assert recording.fingerprint(tmp_path / "trim.wav") != fp


def test_fingerprint_cache(tmp_path):
    _write(tmp_path / "a.wav", np.zeros(100, dtype=np.int16), subtype="PCM_16")
    cache = recording.FingerprintCache(tmp_path / "fp.json")
    fp = cache.get(tmp_path / "a.wav")
    assert recording.FingerprintCache(tmp_path / "fp.json").get(tmp_path / "a.wav") == fp


def test_fingerprint_cache_concurrent_writers_leave_valid_file(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import json

    for i in range(12):
        _write(tmp_path / f"{i}.wav", np.full(100, i, dtype=np.int16), subtype="PCM_16")
    cache = recording.FingerprintCache(tmp_path / "fp.json")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(cache.get, [tmp_path / f"{i}.wav" for i in range(12)]))
    assert len(json.loads((tmp_path / "fp.json").read_text(encoding="utf-8"))) == 12
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_save_leaves_no_temp_file(tmp_path):
    broken = _analysis(traces=[object()])  # not a Trace: save fails while writing the zip
    with pytest.raises(AttributeError):
        A.save(broken, tmp_path / "x.analysis.zip")
    assert list(tmp_path.iterdir()) == []


def test_code_fingerprint_covers_engine_py_and_npz(tmp_path):
    engine_dir = tmp_path / "engine"
    (engine_dir / "models").mkdir(parents=True)
    (engine_dir / "a.py").write_text("x = 1\n", encoding="utf-8")
    (engine_dir / "models" / "w.npz").write_bytes(b"weights-v1")
    fp1 = A.code_fingerprint(engine_dir)
    (engine_dir / "models" / "w.npz").write_bytes(b"weights-v2")
    fp2 = A.code_fingerprint(engine_dir)
    assert fp1 != fp2
    (engine_dir / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert A.code_fingerprint(engine_dir) != fp2


def test_engine_signals_channels(tmp_path):
    from pcg.engine.types import AudioSignal

    data = np.stack([np.ones(100), -np.ones(100)], axis=1).astype(np.float32)
    _write(tmp_path / "s.wav", data, subtype="FLOAT")
    _write(tmp_path / "s.flac", (data * 1000).astype(np.int16), subtype="PCM_16")
    [(ch_m, sig_m)] = recording.engine_signals(tmp_path / "s.wav", "mixed")
    assert ch_m == "mixed" and isinstance(sig_m, AudioSignal) and np.allclose(sig_m.samples, 0.0)
    [(ch_f, sig_f)] = recording.engine_signals(tmp_path / "s.flac", "mixed")
    assert ch_f == "mixed" and isinstance(sig_f, AudioSignal)
    [(ch_r, sig_r)] = recording.engine_signals(tmp_path / "s.wav", "right")
    assert ch_r == "right" and isinstance(sig_r, AudioSignal) and np.allclose(sig_r.samples, -1.0)
    all_sigs = recording.engine_signals(tmp_path / "s.wav", "all")
    assert [c for c, _ in all_sigs] == ["left", "right"]
    assert np.allclose(all_sigs[0][1].samples, 1.0) and np.allclose(all_sigs[1][1].samples, -1.0)


def test_is_inside(tmp_path):
    (tmp_path / "inputs" / "sub").mkdir(parents=True)
    assert recording.is_inside(tmp_path / "inputs" / "sub" / "x.wav", [tmp_path / "inputs"])
    assert not recording.is_inside(tmp_path / "inputs2" / "x.wav", [tmp_path / "inputs"])


def test_analysis_saved_with_a_bpm_hint_still_opens(tmp_path):
    import json
    import zipfile

    src, old = tmp_path / "new.analysis.zip", tmp_path / "old.analysis.zip"
    A.save(_analysis(), src)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(old, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name == "manifest.json":
                data = json.dumps({**json.loads(data), "start_bpm_hint": 88.0}).encode("utf-8")
            zout.writestr(name, data)
    assert A.load(old).recording_name == _analysis().recording_name
