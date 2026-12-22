"""Core engine unit and integration tests on synthetic PCG signals."""
from __future__ import annotations

import numpy as np
import pytest

from pcg.engine import (
    AudioSignal,
    EngineConfig,
    ModelBundle,
    Pipeline,
    StateSpan,
    StateTimeline,
    run_analysis,
)
from pcg.engine.defects import KIND_COVERAGE, KIND_OVERLAP, KIND_PEAK_STATE, KIND_SEQUENCE, find_defects
from pcg.engine.models import validate_feature_schema, validate_tree_model
from pcg.engine.models.bundle import TREE_SCHEMA_VERSION
from pcg.engine.proposals import build_proposals
from pcg.engine.signal import condition_signal
from pcg.engine.types import QualityReport, STATE_DIASTOLE, STATE_S1, STATE_UNKNOWN


def make_synthetic_pcg(
    duration_sec: float = 20.0,
    bpm: float = 75.0,
    sample_rate: int = 2000,
    *,
    systole_sec: float = 0.28,
    hf_burst: tuple[float, float] | None = None,
) -> tuple[AudioSignal, np.ndarray]:
    """Generate a clean synthetic PCG with damped S1 (60 Hz) and S2 (110 Hz) heart sounds."""
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.005, n)

    rr = 60.0 / bpm
    s1_times = np.arange(0.6, duration_sec - 0.6, rr)
    for t_s1 in s1_times:
        dt1 = t - t_s1
        m1 = np.abs(dt1) < 0.06
        x[m1] += 0.9 * np.exp(-0.5 * (dt1[m1] / 0.015) ** 2) * np.sin(2.0 * np.pi * 60.0 * dt1[m1])

        t_s2 = t_s1 + systole_sec
        if t_s2 < duration_sec - 0.1:
            dt2 = t - t_s2
            m2 = np.abs(dt2) < 0.05
            x[m2] += 0.45 * np.exp(-0.5 * (dt2[m2] / 0.012) ** 2) * np.sin(2.0 * np.pi * 110.0 * dt2[m2])

    if hf_burst is not None:
        a, b = hf_burst
        m = (t >= a) & (t <= b)
        x[m] += 0.6 * np.sin(2.0 * np.pi * 750.0 * t[m])

    return AudioSignal(x.astype(np.float32), sample_rate), s1_times


def test_signal_conditioning_computes_immutable_spectrogram_up_front():
    sig_in, _ = make_synthetic_pcg(10.0, bpm=72.0)
    cond = condition_signal(sig_in)
    assert cond.sample_rate == 600
    assert cond.spectrogram.ndim == 2
    assert cond.spectrogram.shape[0] > 900
    assert cond.spectrogram.shape[1] > 10
    assert len(cond.envelope) == len(cond.noise_floor) == len(cond.analysis_audio)


def test_proposals_extract_envelope_peaks():
    sig_in, s1_times = make_synthetic_pcg(12.0, bpm=75.0)
    cond = condition_signal(sig_in)
    props = build_proposals(cond)
    assert props.n_candidates >= len(s1_times)
    assert len(props.trough_height) == props.n_candidates


def test_state_timeline_unknown_margins_eliminate_spurious_coverage_defects():
    spans = [
        StateSpan(100, 140, "S1", s1=120, s2=280, s1_next=500),
        StateSpan(140, 260, "systole", s1=120, s2=280, s1_next=500),
        StateSpan(260, 300, "S2", s1=120, s2=280, s1_next=500),
        StateSpan(300, 500, "diastole", s1=120, s2=280, s1_next=500),
    ]
    tl = StateTimeline(n_samples=700, sample_rate=600, spans=spans)
    dense = tl.to_dense_labels()
    assert np.all(dense[:100] == STATE_UNKNOWN)
    assert np.all(dense[100:140] == STATE_S1)
    assert np.all(dense[300:500] == STATE_DIASTOLE)
    assert np.all(dense[500:] == STATE_UNKNOWN)

    defects = find_defects(tl, {}, 600, 700 / 600.0, QualityReport(failed=False))
    assert [d for d in defects if d.kind in (KIND_COVERAGE, KIND_OVERLAP, KIND_SEQUENCE, KIND_PEAK_STATE)] == []


def test_tree_schema_validation_catches_reordered_or_missing_features():
    valid_model = {
        "schema_version": np.int32(TREE_SCHEMA_VERSION),
        "feature_names": np.asarray(["f_a", "f_b"], dtype="U"),
        "feature": np.asarray([[-1]], dtype=np.int32),
        "threshold": np.asarray([[0.0]], dtype=np.float64),
        "left": np.asarray([[0]], dtype=np.int32),
        "right": np.asarray([[0]], dtype=np.int32),
        "value": np.asarray([[0.5]], dtype=np.float64),
        "bias": np.asarray(0.0, dtype=np.float64),
        "depth": np.int32(1),
    }
    validate_tree_model(valid_model)
    validate_feature_schema(valid_model, ("f_a", "f_b"))

    with pytest.raises(ValueError, match="Feature schema mismatch"):
        validate_feature_schema(valid_model, ("f_b", "f_a"))

    bad = dict(valid_model)
    del bad["feature_names"]
    with pytest.raises(ValueError, match="feature_names"):
        validate_tree_model(bad)


def test_heuristic_pipeline_end_to_end_and_zero_structural_defects():
    sig_in, s1_times = make_synthetic_pcg(20.0, bpm=75.0, hf_burst=(9.0, 10.2))
    res = run_analysis(sig_in, EngineConfig(detector="heuristic"))
    assert res.ok
    assert res.detector_used == "heuristic"
    assert res.timeline is not None
    assert res.metrics is not None
    assert abs(res.metrics.bpm_summary["min_bpm"] - 75.0) < 12.0
    assert abs(res.metrics.bpm_summary["max_bpm"] - 75.0) < 12.0
    structural = [d for d in res.defects if d.kind in (KIND_OVERLAP, KIND_SEQUENCE, KIND_COVERAGE, KIND_PEAK_STATE)]
    assert structural == []


def test_pipeline_rejects_raw_file_paths():
    with pytest.raises(TypeError, match="AudioSignal"):
        Pipeline().run("not_an_audio_signal.wav")  # type: ignore[arg-type]


def test_learned_pipeline_runs_when_weights_present():
    bundle = ModelBundle.default()
    assert bundle.frame_weights is not None
    assert bundle.s1_model is not None
    assert bundle.s2_model is not None
    sig_in, s1_times = make_synthetic_pcg(18.0, bpm=78.0, hf_burst=(8.0, 9.5))
    res = run_analysis(sig_in, EngineConfig(detector="learned"), models=bundle)
    assert res.ok
    assert res.detector_used == "learned"
    assert res.timeline is not None
    assert abs(len(res.s1_peaks) - len(s1_times)) <= 3
    # Verify numeric lens attributions are populated and contain zero tooltip prose dicts
    assert any(attr.lens_scores for attr in res.attributions.values())
    # Verify zero structural defects even with HF noise repair active
    structural = [d for d in res.defects if d.kind in (KIND_OVERLAP, KIND_SEQUENCE, KIND_COVERAGE, KIND_PEAK_STATE)]
    assert structural == []


def test_bundled_models_match_feature_schemas():
    from pcg.engine.detectors.learned.features import build_s1_features, build_s2_cycle_features
    from pcg.engine.models import predict_frames

    bundle = ModelBundle.default()
    sig_in, _ = make_synthetic_pcg(10.0, bpm=75.0)
    cond = condition_signal(sig_in)
    probs = predict_frames(cond.spectrogram, bundle.frame_weights)
    assert probs is not None and probs.shape[1] == 3
    props = build_proposals(cond, probs)
    s1_tbl = build_s1_features(props.candidates, cond.envelope, cond.sample_rate, cond.spectrogram, probs)
    validate_feature_schema(bundle.s1_model, s1_tbl.names)
    s2_tbl = build_s2_cycle_features(props.candidates[:6], cond.envelope, cond.sample_rate, probs)
    validate_feature_schema(bundle.s2_model, s2_tbl.names)


def test_gaussian_kernel_smooth_matches_dense_sum():
    from pcg.engine.math_utils import gaussian_kernel_smooth

    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0.0, 3000.0, 4000))
    y = 70.0 + 30.0 * np.sin(t / 200.0) + rng.normal(0.0, 2.0, t.size)
    t[1500:1520] = t[1499]  # duplicate timestamps
    t_eval = np.concatenate([t, rng.uniform(-50.0, 3050.0, 500), [5000.0]])  # unsorted, out of range
    w = np.exp(-0.5 * ((t[None, :] - t_eval[:, None]) / 1.0) ** 2)
    ws = w.sum(axis=1)
    dense = np.where(ws <= 1e-12, y.mean(), (w @ y) / np.where(ws <= 1e-12, 1.0, ws))
    np.testing.assert_allclose(gaussian_kernel_smooth(t_eval, t, y, 1.0), dense, rtol=1e-12, atol=1e-9)


def test_intersects_any_matches_linear_scan():
    from pcg.engine.timeline.repair import intersects_any, merge_sorted_intervals, spans_intersect

    rng = np.random.default_rng(5)
    n = 100_000
    starts = rng.integers(-500, n + 500, 300)
    merged = merge_sorted_intervals([(int(a), int(a + rng.integers(1, 400))) for a in starts])

    def linear(lo, hi):
        return any(
            min(n, b) > max(0, a) and spans_intersect(lo, hi, max(0, a), min(n, b)) for a, b in merged
        )

    for lo in rng.integers(-1000, n + 1000, 3000):
        hi = int(lo + rng.integers(0, 2000))
        assert intersects_any(int(lo), hi, merged, n) == linear(int(lo), hi)
    assert intersects_any(10, 20, [], n) is False


def test_prominent_peaks_matches_scipy_find_peaks():
    from scipy.signal import find_peaks

    from pcg.engine.signal import _prominent_peaks

    rng = np.random.default_rng(11)
    sr = 600
    env = np.abs(rng.normal(0.0, 0.05, sr * 600)).cumsum() % 1.0  # ripples, plateaus, wraps
    env += np.repeat(rng.uniform(0.0, 2.0, 600), sr)  # level steps
    env[sr * 100:sr * 160] = 0.01  # a minute of silence: the case SciPy scans end to end
    for dist, prom in ((1, 0.05), (int(0.1 * sr), 0.2), (int(0.25 * sr), 1.0)):
        expected = find_peaks(-env, distance=dist, prominence=prom)[0]
        np.testing.assert_array_equal(_prominent_peaks(-env, dist, prom, window=int(20 * sr) | 1), expected)


def test_median_mad_mask_windowed_matches_per_point_loop():
    from pcg.engine.math_utils import median_mad_mask_windowed

    def per_point(t, v, hw, k):
        keep = np.ones(len(v), dtype=bool)
        for i in range(len(v)):
            lo, hi = int(np.searchsorted(t, t[i] - hw, "left")), int(np.searchsorted(t, t[i] + hw, "right"))
            if hi > lo:
                med = float(np.median(v[lo:hi]))
                mad = float(np.median(np.abs(v[lo:hi] - med)))
                if mad > 1e-9:
                    keep[i] = abs(v[i] - med) <= k * mad
        return keep

    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.0, 2000.0, 3000))
    v = 120.0 + 20.0 * np.sin(t / 300.0) + rng.normal(0.0, 4.0, t.size)
    v[::97] += 60.0
    v[50:60] = 100.0  # flat run: MAD of zero
    t[200:210] = t[200]  # duplicate timestamps
    v[300] = np.nan
    for hw, k in ((10.0, 2.0), (3.0, 3.0), (0.0, 2.0)):
        np.testing.assert_array_equal(median_mad_mask_windowed(t, v, hw, k), per_point(t, v, hw, k))
    assert median_mad_mask_windowed(np.empty(0), np.empty(0), 10.0, 2.0).size == 0


def test_chunked_frame_model_matches_single_pass(monkeypatch):
    from pcg.engine.models import frame_cnn
    from pcg.engine.models.bundle import FRAME_MODEL_PATH

    weights = dict(np.load(FRAME_MODEL_PATH))
    spec = np.random.default_rng(2).standard_normal((9_001, weights["down0_w0"].shape[1])).astype(np.float32)
    whole = frame_cnn._state_logits_pass(spec, weights)
    monkeypatch.setattr(frame_cnn, "_CHUNK_FRAMES", 10 * frame_cnn.STRIDE)  # chunks narrower than their context
    np.testing.assert_allclose(frame_cnn.state_logits(spec, weights), whole, atol=1e-4)


def test_local_frame_period_matches_per_tick_autocorrelation():
    from scipy.ndimage import median_filter
    from scipy.signal import correlate

    from pcg.engine.detectors.learned.features import local_frame_period

    def per_tick(frame_probs, frame_rate=100):
        ticks = np.arange(0, len(frame_probs), frame_rate)
        lo, hi = round(0.25 * frame_rate), round(1.60 * frame_rate)
        periods = []
        for t in ticks:
            x = frame_probs[max(0, t - 4 * frame_rate) : t + 4 * frame_rate, 1].astype(np.float64)
            if np.ptp(x) == 0:
                periods.append(0)
                continue
            x = x - x.mean()
            ac = correlate(x, x, mode="full")[len(x) - 1 :]
            if len(ac) <= lo or ac[0] == 0:
                periods.append(0)
                continue
            peak = lo + int(ac[lo:hi].argmax())
            periods.append(peak if ac[peak] > 0.15 * ac[0] else 0)
        return ticks, median_filter(np.asarray(periods, dtype=np.float64), size=3, mode="nearest")

    rng = np.random.default_rng(3)
    t = np.arange(30_000) / 100.0
    probs = np.zeros((t.size, 3), dtype=np.float32)
    probs[:, 1] = (0.5 + 0.5 * np.cos(2 * np.pi * t * (1.1 + 0.3 * np.sin(t / 60)))) ** 8 + 0.1 * rng.random(t.size)
    probs[5_000:6_500, 1] = 0.3  # flat stretch
    probs[12_000:14_000, 1] = rng.random(2_000)  # no rhythm
    for fp in (probs, probs[:350], probs[:1]):
        want, got = per_tick(fp), local_frame_period(fp)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])


def test_silent_s2_becomes_a_lone_s1_instead_of_a_measured_s2():
    sr, duration = 2000, 40.0
    x = np.random.default_rng(0).normal(0.0, 0.002, int(sr * duration))

    def burst(at: float, hz: float, amp: float) -> None:
        n = int(0.08 * sr)
        i = int(at * sr)
        x[i : i + n] += amp * np.sin(2 * np.pi * hz * np.arange(n) / sr) * np.hanning(n)

    for s1 in np.arange(0.5, duration - 1.0, 0.8):
        burst(s1, 60.0, 0.5)
        if not 15.0 < s1 < 25.0:
            burst(s1 + 0.3, 90.0, 0.35)
    res = run_analysis(AudioSignal(x.astype(np.float32), sr))
    s2 = [s for s in res.timeline.real_spans() if s.state == "S2"]
    silent = {s.source for s in s2 if 15.5 < s.center / res.sample_rate < 24.5}
    heard = {s.source for s in s2 if 2.0 < s.center / res.sample_rate < 14.0}
    assert silent == {"nominal_s2"} and heard == {"measured"}
    lone = [k / res.sample_rate for k, a in res.attributions.items() if a.label == "Lone S1"]
    assert len([t for t in lone if 15.0 < t < 25.0]) >= 10 and not [t for t in lone if t < 14.0]
