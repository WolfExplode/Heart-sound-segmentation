"""The BPM curve score: it follows the rate, not the labels."""
import numpy as np
import pytest

from benchmarking.curve import compare_curves, summarize, true_curve
from pcg.engine import EngineConfig
from pcg.engine.metrics import calculate_metrics

CFG = EngineConfig()
RATE = 600
BEATS = np.arange(1.0, 100.0, 0.6)  # 100 BPM
WHOLE = [(0.0, 100.0)]


def _drawn(beats, **kw):
    return calculate_metrics(np.rint(np.asarray(beats) * RATE).astype(np.int64), RATE, 100.0, CFG.metrics, **kw)


def _compare(beats, windows=WHOLE, **kw):
    return compare_curves(BEATS, windows, 100.0, _drawn(beats, **kw), CFG)


def test_right_beats_give_no_error():
    c = _compare(BEATS)
    assert c["all"]["error_sum"] / c["points"] < 0.2 and c["all"]["within"] == c["points"] and not c["deviations"]


def test_swapped_sounds_keep_the_curve():
    c = _compare(BEATS + 0.22)  # every S2 called S1: no S1 is right, the rate is
    assert c["all"]["error_sum"] / c["points"] < 0.2 and not c["deviations"]


def test_doubled_beats_are_found_where_they_happen():
    extra = BEATS[(BEATS > 40) & (BEATS < 60)] + 0.3
    c = _compare(np.sort(np.r_[BEATS, extra]))
    (d,) = c["deviations"]
    assert d["kind"] == "about double" and 37 < d["start"] < 41 and 59 < d["end"] < 63
    assert c["all"]["max_error"] == pytest.approx(100, abs=5) and abs(c["all"]["min_error"]) < 1


def test_missing_curve_counts_against_the_whole_curve_only():
    c = _compare(BEATS[BEATS < 50])
    s = summarize([{"file": "a", "curve": c}])
    assert 45 < s["all"]["within_5bpm_pct"] < 55 and s["solid"]["within_5bpm_pct"] == 100
    assert 45 < s["solid"]["shown_pct"] < 55
    failed = summarize([{"file": "a", "curve": compare_curves(BEATS, WHOLE, 100.0, None, CFG)}])
    assert failed["files"] == 1 and failed["all"]["within_5bpm_pct"] == 0 and failed["all"]["mean_error"] is None


def test_labels_do_not_make_a_beat_across_an_unlabelled_gap():
    beats = BEATS[(BEATS < 40) | (BEATS > 43)]
    t, y = true_curve(beats, [(0.5, 40.0), (43.0, 100.0)], 100.0, CFG)
    assert np.nanmin(y) > 99 and np.isnan(y[(t > 40) & (t < 43)]).all()
    assert compare_curves([1.0], WHOLE, 100.0, None, CFG) is None
