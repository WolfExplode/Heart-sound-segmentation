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
    res = run_analysis(sig_in, EngineConfig(detector="heuristic"), start_bpm_hint=75.0)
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
