"""The engine's fast routines give what the plain SciPy and NumPy ones give."""
import numpy as np
import pytest
from scipy.signal import lombscargle, resample_poly

from pcg import analysis
from pcg.engine import beat_timing, metrics, signal


@pytest.mark.parametrize("n", [5, 4000, 3 * 700 * 22 + 13])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_decimating_in_blocks_changes_nothing(monkeypatch, n, dtype):
    monkeypatch.setattr(beat_timing, "_DECIMATE_BLOCK", 700)
    x = np.random.default_rng(0).normal(size=n).astype(dtype)
    got = beat_timing._decimate(x, 22)
    assert got.dtype == dtype and np.array_equal(got, resample_poly(x, 1, 22))


@pytest.mark.parametrize("n, window, gaps", [(40, 101, 0), (900, 101, 0), (900, 100, 0), (900, 101, 40), (900, 7, 300)])
@pytest.mark.parametrize("q", [0.0, 0.2, 0.5, 0.83, 1.0])
def test_sliding_quantile_matches_numpy(n, window, gaps, q):
    rng = np.random.default_rng(n + gaps)
    x = np.round(rng.normal(size=n), 1)  # with ties
    x[rng.integers(0, n, gaps)] = np.nan
    got = signal._rolling_quantile(x, window, q)
    for i in range(n):
        near = x[max(0, i - window // 2) : i + (window - 1 - window // 2) + 1]
        near = near[np.isfinite(near)]
        if len(near) == window:  # SciPy's rank filter does these, which rounds differently
            assert got[i] == pytest.approx(np.quantile(near, q), abs=1e-12)
        elif len(near) >= 3:
            assert got[i] == np.quantile(near, q)


def test_shared_waves_give_scipys_periodogram():
    rng = np.random.default_rng(1)
    times = 1000.0 + np.cumsum(rng.uniform(0.4, 1.1, 400))
    rr = metrics._rr_series(times, 1, metrics.MetricsConfig())
    waves = metrics._Waves(rr, 120.0)
    for first in (0, 57, 200):
        beats = np.delete(np.arange(first, first + 150), [3, 90])
        y = rr.rr_ms[beats] - rr.rr_ms[beats].mean()
        want = lombscargle(rr.end[beats] - rr.end[beats[0]], y, 2.0 * np.pi * waves.freqs)
        np.testing.assert_allclose(waves.periodogram(y, beats), want, rtol=1e-8, atol=1e-10 * want.max())


def test_an_engine_known_to_give_the_same_results_is_not_stale(monkeypatch):
    class Saved:
        run_settings, params = {}, analysis._jsonable(analysis.current_config_params())
        code_fingerprint = "before"

    monkeypatch.setattr(analysis, "_SAME_RESULTS", {"now": ("before",)})
    assert analysis.stale_reasons(Saved, code_fp="now") == []
    assert analysis.stale_reasons(Saved, code_fp="later") == ["engine code or model weights changed"]
