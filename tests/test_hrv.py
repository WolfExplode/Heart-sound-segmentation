"""HRV must describe real beat-to-beat timing, not detection mistakes or interpolated beats."""
from __future__ import annotations

import numpy as np
import pytest

from pcg.engine import EngineConfig
from pcg.engine.config import MetricsConfig
from pcg.engine.metrics import beat_support, calculate_global_hrv_frequency, calculate_metrics, calculate_windowed_hrv

SR = 600


def _peaks(rr_sec: np.ndarray) -> np.ndarray:
    return np.rint(np.cumsum(np.r_[1.0, rr_sec]) * SR).astype(np.int64)


def _noisy_rr(n: int = 400) -> np.ndarray:
    return 0.8 + 0.02 * np.random.default_rng(0).standard_normal(n)


def _summary(peaks: np.ndarray, **kw) -> dict:
    return calculate_metrics(peaks, SR, peaks[-1] / SR + 1.0, **kw).hrv_summary


def test_clean_series_matches_textbook_definitions():
    peaks = _peaks(_noisy_rr(40))
    rr = np.diff(peaks) / SR * 1000.0
    hrv = calculate_windowed_hrv(peaks, SR)
    assert len(hrv) == 1
    assert hrv.sdnn[0] == pytest.approx(np.std(rr))
    assert hrv.rmssdc[0] == pytest.approx(np.sqrt(np.mean(np.diff(rr) ** 2)) / (np.mean(rr) / 1000.0))


@pytest.mark.parametrize("damage", ["missed", "extra", "dropout"])
def test_detection_mistakes_do_not_inflate_hrv(damage):
    clean = _peaks(_noisy_rr())
    if damage == "missed":
        bad = np.delete(clean, [100, 250])
    elif damage == "extra":
        bad = np.sort(np.r_[clean, clean[[100, 250]] + int(0.3 * SR)])
    else:
        bad = clean.copy()
        bad[200:] += 10 * SR
    a, b = _summary(clean), _summary(bad)
    assert b["avg_sdnn"] == pytest.approx(a["avg_sdnn"], rel=0.05)
    assert b["avg_rmssdc"] == pytest.approx(a["avg_rmssdc"], rel=0.05)
    assert b["valid_interval_pct"] < a["valid_interval_pct"] == 100.0


def test_unusable_recording_reports_no_hrv():
    rr = np.tile([0.5, 1.1], 60)
    peaks = _peaks(rr)
    assert calculate_windowed_hrv(peaks, SR).empty
    summary = _summary(peaks)
    assert "avg_rmssdc" not in summary and summary["valid_interval_pct"] < 10.0


@pytest.mark.parametrize("freq,band", [(0.02, "vlf_power"), (0.10, "lf_power"), (0.25, "hf_power")])
def test_band_powers_are_in_ms2_and_land_in_the_right_band(freq, band):
    # A 30 ms modulation has variance 30^2 / 2 = 450 ms^2; the slow drift must not leak in.
    t, rr = 0.0, []
    while t < 620.0:
        rr.append(0.6 + 0.0001 * t + 0.030 * np.sin(2 * np.pi * freq * t))
        t += rr[-1]
    out = calculate_global_hrv_frequency(_peaks(np.asarray(rr)), SR)
    assert out[band] == pytest.approx(450.0, rel=0.12)
    assert out[band] > 0.9 * out["total_power"]


def test_windowed_lf_hf_needs_two_minutes_of_beats():
    assert calculate_windowed_hrv(_peaks(np.random.default_rng(0).normal(0.4, 0.01, 150)), SR).lf_hf_ratio is None
    hrv = calculate_windowed_hrv(_peaks(np.random.default_rng(0).normal(0.4, 0.01, 600)), SR)
    assert np.isfinite(hrv.lf_hf_ratio).any() and np.isnan(hrv.lf_hf_ratio[0])


def test_five_minute_powers_reach_the_summary():
    summary = _summary(_peaks(_noisy_rr(500)))
    assert {"global_lf_power", "global_hf_power", "global_lf_hf_ratio"} <= summary.keys()
    assert all(np.isscalar(v) for v in summary.values())


def test_hrv_settings_round_trip():
    cfg = EngineConfig(metrics=MetricsConfig(hrv_min_valid_fraction=0.5))
    assert EngineConfig.from_dict(cfg.to_dict()) == cfg


def test_bpm_is_blank_where_no_beats_were_found():
    from pcg.app.recovery import measure_recovery

    beats = np.r_[np.arange(10.0, 70.0, 0.4), np.arange(160.0, 250.0, 60 / 90)]  # 150 BPM, 90 s of nothing, 90 BPM
    m = calculate_metrics(np.rint(beats * SR).astype(np.int64), SR, 300.0)

    def at(t):
        return m.smoothed_bpm[np.searchsorted(m.bpm_times, t)]

    assert at(40) == pytest.approx(150, abs=0.5) and at(200) == pytest.approx(90, abs=0.5)
    assert np.isnan([at(t) for t in (2, 80, 115, 155, 280)]).all()
    assert m.bpm_summary["min_bpm"] > 85 and m.bpm_summary["start_bpm"] == pytest.approx(150, abs=0.5)
    assert m.peak_bpm_time_sec < 70

    lines, cutoff = measure_recovery(m.bpm_times, m.smoothed_bpm, 35.0)
    assert [round(x.end - x.start) for x in lines] == [30] and cutoff < 71


def test_bpm_curve_has_no_holes_in_a_continuous_recording():
    peaks = _peaks(np.full(100, 1.5))
    m = calculate_metrics(peaks, SR, peaks[-1] / SR + 1.0)
    assert np.isfinite(m.smoothed_bpm).all()


def test_annotation_chart_curve_breaks_across_gaps():
    from pcg import annotation as an
    from pcg.export import annotation_bpm_curve

    beats = np.r_[np.arange(1.0, 20.0, 0.8), np.arange(40.0, 60.0, 0.8)]
    spans = tuple(an.Span("S1", b, b + 0.1) for b in beats if b < 20) + (an.Span("noisy", 21, 39),)
    spans += tuple(an.Span("S1", b, b + 0.1) for b in beats if b > 20)
    t, bpm = annotation_bpm_curve(spans)
    assert np.all(np.diff(t) > 0) and np.isnan(bpm).sum() == 1
    assert 20 < t[np.isnan(bpm)][0] < 40


def _with_doubt(n_beats, first, last):
    """Beats at 100 BPM, except twice as many between *first* and *last* seconds, where FrameNet is unsure."""
    beats = np.arange(n_beats) * 0.6 + 1.0
    extra = beats[(beats > first) & (beats < last)] + 0.3
    beats = np.sort(np.r_[beats, extra])
    peaks = np.rint(beats * SR).astype(np.int64)
    duration = beats[-1] + 1.0
    t = np.arange(int(duration * 100)) / 100
    probs = np.full((len(t), 4), 0.01)
    probs[:, 1] = np.where((t > first) & (t < last), 0.6, 0.97)
    return peaks, probs, duration


def test_doubtful_beats_leave_the_reported_bpm():
    peaks, probs, duration = _with_doubt(200, 50.0, 60.0)
    support = beat_support(peaks, SR, probs, 100)
    assert len(support) == len(peaks) - 1 and support.max() == pytest.approx(0.97)
    cfg = MetricsConfig(instant_bpm_outlier_mad_k=1e9)  # let the wrong beats through
    plain = calculate_metrics(peaks, SR, duration, cfg)
    m = calculate_metrics(peaks, SR, duration, cfg, support=support)
    assert plain.bpm_summary["max_bpm"] > 150 and np.isnan(plain.uncertain_bpm).all()
    # Smoothing still carries a little of the doubtful stretch past the margin
    assert m.bpm_summary["max_bpm"] < 120 and m.hrv_summary["max_bpm"] < 120
    middle = np.searchsorted(m.bpm_times, 55.0)
    assert np.isnan(m.smoothed_bpm[middle]) and m.uncertain_bpm[middle] > 150
    np.testing.assert_array_equal(m.full_bpm, plain.smoothed_bpm)


def test_a_mostly_doubtful_curve_is_marked_but_still_gives_figures():
    peaks, probs, duration = _with_doubt(200, 10.0, 110.0)
    m = calculate_metrics(peaks, SR, duration, support=beat_support(peaks, SR, probs, 100))
    assert m.uncertain_fraction > 0.8 and np.isfinite(m.smoothed_bpm).any()
    assert m.bpm_summary["max_bpm"] == pytest.approx(np.nanmax(m.full_bpm))


def test_doubtful_bpm_is_rebuilt_from_the_sound():
    """Extra beats double the curve for 4 s, but FrameNet's S1 probability keeps repeating at 100 BPM."""
    peaks, probs, duration = _with_doubt(200, 50.0, 54.0)
    t = np.arange(len(probs)) / 100
    probs[:, 0] = np.exp(-(((t - 1.0 + 0.3) % 0.6 - 0.3) / 0.03) ** 2)
    support = np.where((peaks[1:] > 47 * SR) & (peaks[1:] < 57 * SR), 0.5, 0.95)
    before = calculate_metrics(peaks, SR, duration, support=support)
    after = calculate_metrics(peaks, SR, duration, support=support, s1_prob=probs[:, 0])
    middle = np.searchsorted(before.bpm_times, 52.0)
    assert before.full_bpm[middle] > 150 and after.full_bpm[middle] == pytest.approx(100, abs=3)
    np.testing.assert_array_equal(before.smoothed_bpm, after.smoothed_bpm)  # only the doubtful part changes
    assert np.nanmax(np.abs(np.diff(after.full_bpm))) < 6  # and it joins up
