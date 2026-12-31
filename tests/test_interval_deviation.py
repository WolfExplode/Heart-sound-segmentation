"""RR and S1-S2 deviation: each interval against the one expected from the beats around it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace

import numpy as np
import pytest

from pcg import annotation as an
from pcg.app.summary import summary_html
from pcg.engine import AudioSignal
from pcg.interval_deviation import (
    MIN_BEATS, MIN_PAIRS, Systole, _bpm_at, expected_systole_ms, rr_deviation, systole_deviation,
)


def _times(rr):
    return np.r_[0.0, np.cumsum(rr)]


def _of(rr, usable=None, **kw):
    return rr_deviation(_times(rr), np.ones(len(rr), dtype=bool) if usable is None else usable, **kw)


def test_long_and_short_beats_stand_out_by_their_own_size():
    rr = np.full(60, 1.0)
    rr[20], rr[40] = 1.04, 0.97
    d = _of(rr)
    assert d.ms[20] == pytest.approx(40) and d.ms[40] == pytest.approx(-30)
    others = np.delete(d.ms, [20, 40])
    assert np.nanmax(np.abs(others)) < 1e-6  # a stray beat does not shift what is expected of its neighbours
    assert np.isnan(d.ms[:MIN_PAIRS]).all() and np.isfinite(d.ms[MIN_PAIRS:-MIN_PAIRS]).all()


def test_a_changing_heart_rate_is_not_deviation_even_beside_unusable_beats():
    rr = 0.4 + 0.003 * np.arange(120)
    usable = np.ones(120, dtype=bool)
    usable[[50, 53, 54]] = False
    d = _of(rr, usable)
    assert np.isnan(d.ms[[50, 53, 54]]).all()
    assert np.isfinite(d.ms[[49, 51, 52, 55]]).all() and np.nanmax(np.abs(d.ms)) < 1e-6


def test_nothing_is_measured_across_a_cut():
    a, b = _times(np.full(40, 0.5)), 100.0 + _times(np.full(40, 1.0))
    d = rr_deviation(np.r_[a, b], np.ones(81, dtype=bool), cuts=(60.0,))
    assert len(d.ms) == 80 and np.nanmax(np.abs(d.ms)) < 1e-6
    assert np.isnan(d.ms[36:44]).all()


def test_typical_value_and_timing_noise():
    rng = np.random.default_rng(0)
    beats = np.arange(4000) * 0.5
    still = rr_deviation(beats + 0.002 * rng.standard_normal(4000), np.ones(3999, dtype=bool), np.full(4000, 0.002))
    typical = still.typical()
    assert typical.ms == pytest.approx(typical.noise_ms, rel=0.05)  # a regular heart shows only the noise
    assert typical.pct == pytest.approx(typical.ms / 5.0, rel=0.02)
    assert still.typical(99.75, 200.25).beats == 200
    few = still.typical(100, 100 + 0.5 * (MIN_BEATS - 1))
    assert few.beats < MIN_BEATS and np.isnan(few.ms)
    assert np.isnan(_of(np.full(50, 0.8)).typical().noise_ms)  # unknown errors


@pytest.mark.parametrize("n", [0, 1, 2, 5])
def test_too_few_beats(n):
    d = rr_deviation(np.arange(float(n)), np.ones(max(0, n - 1), dtype=bool))
    assert len(d.ms) == max(0, n - 1) and np.isnan(d.ms).all() and np.isnan(d.typical().ms)


def test_summary_shows_rr_deviation_instead_of_sdnn_and_rmssd():
    rr = 0.8 + 0.02 * np.random.default_rng(0).standard_normal(200)
    a = SimpleNamespace(
        summary={"hrv": {"avg_bpm": 75.0, "sdnn_ms": 20.0, "rmssd_ms": 28.0}}, defects=(), cuts=(), channel="mixed",
        run_settings={}, created="", stale_reasons=(), fingerprint="fp", algorithm_used="x")
    d = _of(rr, error=np.full(201, 0.001))
    html = summary_html(a, "r.wav", d, from_labels=True, updating=True)
    assert f"{d.typical().ms:.1f} ms ({d.typical().pct:.1f}%)" in html and "from your labels, updating…" in html
    assert "SDNN" not in html and "RMSSD" not in html
    assert "Typical" not in summary_html(a, "r.wav", updating=True)
    assert "Analyze the recording again" in summary_html(a, "r.wav", rr_deviation(np.empty(0), np.empty(0, dtype=bool)))


RATE = 2000


def _heart(systole, noise=0.0, rr=0.7, seed=0):
    """Audio of a heart with these S1-S2 intervals, and its sounds labelled up to 8 ms off as 100 ms spans."""
    rng = np.random.default_rng(seed)
    s1 = 0.5 + rr * np.arange(len(systole))
    s2 = s1 + systole
    t = np.arange(int((s1[-1] + 1.0) * RATE)) / RATE
    x = noise * rng.standard_normal(len(t))
    for times, low, high in ((s1, 35, 80), (s2, 45, 110)):
        for at in times:
            near = slice(int((at - 0.06) * RATE), int((at + 0.06) * RATE))
            u = t[near] - at
            x[near] += np.exp(-0.5 * (u / 0.014) ** 2) * (np.sin(2 * np.pi * low * u) + np.sin(2 * np.pi * high * u))
    label = lambda kind, c: an.Span(kind, c - 0.05, c + 0.05)  # noqa: E731
    spans = [label(kind, c + rng.uniform(-0.008, 0.008)) for kind, times in (("S1", s1), ("S2", s2)) for c in times]
    return tuple(sorted(spans, key=lambda s: s.start)), AudioSignal(x, RATE), s1


def test_s1_s2_deviation_is_from_the_same_formula_for_every_recording():
    rng = np.random.default_rng(1)
    vary = 0.004 * rng.standard_normal(150)
    drift = 0.0002 * np.arange(150)
    bpm = 60 / 0.7
    assert expected_systole_ms(bpm) == pytest.approx(283.3, abs=0.1)
    spans, signal, _ = _heart(0.30 + vary + drift)
    found = systole_deviation(spans, signal)
    d = found.deviation
    known = np.isfinite(d.ms)
    assert known.mean() > 0.9 and d.usable.all()
    assert d.expected_ms[known] == pytest.approx(283.3, abs=1.5)
    # Matching a sound to its neighbours finds changes, not where it begins: a constant few ms stay open.
    assert np.std(d.ms[known] - 1000 * (0.30 + vary + drift)[known]) < 1.0  # slow changes stay in
    ms, pct = d.offset()
    assert ms == pytest.approx(1000 * np.median(0.30 + vary + drift) - 283.3, abs=5) and pct == pytest.approx(ms / 2.833, rel=0.05)
    assert found.beat_to_beat.ms == pytest.approx(2.7, abs=0.7) and found.agreement > 0.9  # without the slow change


def test_expected_s1_s2_follows_the_heart_rate_despite_missing_labels():
    s1 = np.r_[0.0, np.cumsum(np.r_[np.full(60, 1.0), np.full(60, 0.5)])]
    spans = tuple(an.Span("S1", t, t + 0.1) for i, t in enumerate(s1) if i not in (20, 30, 90))
    bpm = _bpm_at(spans, np.array([25.0, 80.0]), ())
    assert bpm == pytest.approx([60, 120])
    assert expected_systole_ms(bpm) == pytest.approx([318, 237])
    assert np.isnan(_bpm_at(spans[:5], np.array([2.0]), ())).all()
    cut = _bpm_at(spans, np.array([58.0, 62.0]), (60.02,))
    assert cut == pytest.approx([60, 120])


def test_agreement_tells_timing_error_from_variation():
    for noise in (0.0, 0.3, 1.2):
        spans, signal, _ = _heart(np.full(150, 0.28), noise=noise)
        agreement = systole_deviation(spans, signal).agreement
        assert agreement is None or agreement < 0.3


def test_s1_s2_intervals_that_cannot_be_measured_are_left_out():
    spans, signal, s1 = _heart(np.full(100, 0.28))
    s2 = [s for s in spans if s.kind == "S2"]
    gone = tuple(s for s in spans if s not in (s2[30], s2[31]))  # inaudible
    noisy = an.paint_noisy(gone, s1[60] + 0.1, s1[60] + 0.15, 71.0)
    doubted = np.ones(99, dtype=bool)
    doubted[80] = False
    d = systole_deviation(noisy, signal, beats=(s1, doubted)).deviation
    measured = {int(round((t - 0.5) / 0.7)) for t in d.start}
    assert set(range(99)) - measured == {30, 31, 60, 80}
    cut = systole_deviation(spans, signal, cuts=(s1[50] + 0.14,)).deviation
    assert len(cut.start) == 99  # not the beat that the cut runs through

    spans, signal, _ = _heart(np.where(np.arange(100) == 50, 0.40, 0.28))
    wrong = systole_deviation(spans, signal).deviation
    assert np.isnan(wrong.ms[50]) and np.isfinite(wrong.ms[[49, 51]]).all()


def test_s1_s2_deviation_without_audio_or_sounds():
    spans, signal, _ = _heart(np.full(40, 0.28))
    for found in (systole_deviation(spans, None), systole_deviation((), signal),
                  systole_deviation(tuple(s for s in spans if s.kind == "S1"), signal)):
        assert not len(found.deviation.ms) and np.isnan(found.beat_to_beat.ms) and found.agreement is None
        assert np.isnan(found.deviation.offset()).all()


@pytest.mark.parametrize("agreement,text", [(0.8, "Yes"), (0.4, "Partly"), (0.1, "No, mostly timing error"), (None, "Unknown")])
def test_summary_says_whether_s1_s2_deviation_can_be_trusted(agreement, text):
    a = SimpleNamespace(summary={}, defects=(), cuts=(), channel="mixed", run_settings={}, created="",
                        stale_reasons=(), fingerprint="fp", algorithm_used="x")
    d = _of(0.28 + 0.003 * np.random.default_rng(0).standard_normal(60))
    html = summary_html(a, "r.wav", d, systole=Systole(d, d.typical(), agreement))
    assert "Against the formula" in html and f">{text}" in html
