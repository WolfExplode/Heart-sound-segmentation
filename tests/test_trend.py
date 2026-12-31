"""Rising, level and falling heart rate."""
import csv
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from pcg import export
from pcg.present import Trace
from pcg.interval_deviation import IntervalDeviation
from pcg.trend import FALLING, LEVEL, PLATEAU, RISING, TrendMark, bpm_peak, bpm_trend, paint

# Rest, climb to 170, hold, fall back to 110, rest.
KNOTS = ([0, 120, 300, 480, 660, 900], [90, 90, 170, 170, 110, 110])
T = np.arange(0.0, 900.0, 0.5)
WORKOUT = np.interp(T, *KNOTS)


def _trends(bpm, t=T):
    return [s.trend for s in bpm_trend(t, bpm)]


def test_a_workout_is_split_at_its_turning_points():
    segments = bpm_trend(T, WORKOUT)
    assert [s.trend for s in segments] == [LEVEL, RISING, LEVEL, FALLING, LEVEL]
    assert [s.end for s in segments[:-1]] == pytest.approx([120, 300, 480, 660], abs=15)
    assert segments[1].end_bpm - segments[1].start_bpm == pytest.approx(80, abs=6)


@pytest.mark.parametrize("at, size, width", [(210, -15, 12), (210, 40, 4), (570, 15, 12), (400, -8, 15)])
def test_brief_dips_and_spikes_do_not_split_a_segment(at, size, width):
    bumped = WORKOUT + size * np.exp(-(((T - at) / width) ** 2))
    assert _trends(bumped) == _trends(WORKOUT)


def test_small_wander_is_level():
    assert _trends(120 + 3 * np.sin(2 * np.pi * T / 150)) == [LEVEL]


def test_an_unsteady_heart_rate_without_an_effort_is_not_marked():
    # Drifts by 15 BPM, then swings by 25 BPM around a slow climb.
    drift = np.interp(T, [0, 140, 200, 400, 630, 760, 900], [125, 117, 130, 117, 133, 115, 130])
    swings = 125 + 12 * np.sin(2 * np.pi * T / 70) + T / 40
    for bpm in (drift, swings):
        assert _trends(bpm) == [LEVEL] and bpm_peak(T, bpm) is None


def test_segments_stop_at_gaps():
    gap = np.where((T > 200) & (T < 260), np.nan, WORKOUT)
    assert not any(s.start < 230 < s.end for s in bpm_trend(T, gap))
    assert bpm_trend([], []) == () and bpm_trend(T, np.full(len(T), np.nan)) == ()


def test_painting_replaces_what_was_marked_there():
    marks = paint((), RISING, 100, 300, 900)
    marks = paint(marks, FALLING, 250, 150, 900)  # dragged leftwards
    assert marks == (TrendMark(100, 150, RISING), TrendMark(150, 250, FALLING), TrendMark(250, 300, RISING))
    assert paint(marks, RISING, 150, 250, 900) == (TrendMark(100, 300, RISING),)
    assert paint(marks, RISING, 400, 400.5, 900) is marks  # a click, not a drag
    assert paint((), FALLING, 800, 1000, 900) == (TrendMark(800, 900, FALLING),)


def test_marks_override_the_automatic_trend():
    automatic = bpm_trend(T, WORKOUT)
    marks = paint(paint((), LEVEL, 500, 900, 900), RISING, 700, 800, 900)
    marked = bpm_trend(T, WORKOUT, marks)
    assert [s.trend for s in marked] == [LEVEL, RISING, LEVEL, FALLING, LEVEL, RISING, LEVEL]
    assert marked[:3] == automatic[:3]
    assert [s.by_hand for s in marked] == [False] * 4 + [True] * 3
    assert marked[3].end == 500 and marked[3].end_bpm == pytest.approx(np.interp(500, *KNOTS), abs=3)

    steady = np.full(len(T), 120.0)
    assert bpm_peak(T, steady) is None
    assert bpm_peak(T, steady, (TrendMark(100, 200, RISING),)) is not None
    assert bpm_peak(T, WORKOUT, (TrendMark(0, 900, LEVEL),)) is None


def test_plateau_hrv_uses_only_the_beats_inside_each_plateau():
    # Beats alternate 30 ms around the expected interval until 660 s, 10 ms until 760 s, then 20 ms.
    end = np.arange(0.5, 900.0, 0.5)
    size = np.select([end <= 660, end < 760], [30.0, 10.0], 20.0)
    n = len(end)
    deviation = IntervalDeviation(end - 0.5, end, 500 + size * (-1.0) ** np.arange(n), np.full(n, 500.0), np.full(n, 2.0),
                            np.ones(n, dtype=bool))
    bpm = {"y": WORKOUT}
    a = SimpleNamespace(trace=lambda name: Trace(name, "Result", "bpm", "line", T, bpm["y"]) if name == "BPM" else None,
                        params={}, cuts=())
    marks = (TrendMark(0, 100, RISING), TrendMark(660, 750, PLATEAU), TrendMark(780, 890, PLATEAU))
    first, second = export.plateau_hrv(a, marks, deviation)
    assert (first.bpm, second.bpm) == pytest.approx((110, 110), abs=1)
    assert (first.deviation.ms, second.deviation.ms, first.deviation.pct) == pytest.approx((10, 20, 2))
    assert second.from_peak - first.from_peak == 120 and first.from_peak > 0

    short, = export.plateau_hrv(a, (TrendMark(800, 805, PLATEAU),), deviation)
    assert np.isnan(short.deviation.ms)
    assert np.isnan(export.plateau_hrv(a, marks)[0].deviation.ms)  # not calculated yet

    bpm["y"] = np.full(len(T), 100.0)
    steady, = export.plateau_hrv(a, (TrendMark(100, 300, PLATEAU),))
    assert steady.from_peak is None and steady.bpm == pytest.approx(100)  # a plateau is no effort, so no peak


def test_trend_csv(tmp_path):
    bpm = np.interp(T, [0, 120, 300, 400, 480, 660, 900], [90, 90, 165, 172, 165, 110, 110])
    export.write_trend_csv(tmp_path / "trend.csv", bpm_trend(T, bpm), bpm_peak(T, bpm))
    header, *rows = csv.reader((tmp_path / "trend.csv").open(encoding="utf-8"))
    assert header == ["start_sec", "end_sec", "trend", "start_bpm", "end_bpm", "side_of_peak", "sec_from_peak", "by_hand"]
    sides = [r[5] for r in rows]
    assert sides == sorted(sides, reverse=True) and set(sides) == {"before", "after"}
    first_after = rows[sides.index("after")]
    assert float(first_after[0]) == pytest.approx(400, abs=10) and float(first_after[6]) == 0


def test_the_peak_ignores_spikes_and_needs_an_effort():
    spiked = WORKOUT + 80 * np.exp(-(((T - 60) / 4) ** 2)) + np.interp(T, [300, 390, 480], [0, 6, 0])
    peak = bpm_peak(T, spiked)
    assert peak.time == pytest.approx(390, abs=5) and peak.bpm == pytest.approx(175, abs=2)
    assert bpm_peak(T, 120 + 3 * np.sin(2 * np.pi * T / 150)) is None and bpm_peak([], []) is None


def test_the_graph_shades_rises_and_falls(tmp_path):
    from PySide6 import QtCore, QtWidgets

    from pcg.analysis import Library
    from pcg.app.state import Settings
    from pcg.app.workspace import Workspace

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    ws = Workspace(settings, Library(tmp_path / "library"))
    items = ws.lanes["bpm"].items
    ws.renderer.draw_trend((T, WORKOUT))
    assert items["_trend_rising"].row.starts == pytest.approx([120], abs=15)
    assert items["_trend_falling"].row.ends == pytest.approx([660], abs=15)
    ws.renderer.draw_trend(None)
    assert not [k for k in items if k.startswith("_trend")]

    from pcg.app.plot_renderer import BPM_PEAK, PSEUDO_TRACES

    assert not next(m for m in PSEUDO_TRACES if m.name == BPM_PEAK).visible  # off until asked for
    assert ws.renderer.peak_distance_text(500.0) == ""
    ws.renderer.draw_peak((T, WORKOUT + np.interp(T, [300, 390, 480], [0, 6, 0])))
    at = items["_peak"].value()
    assert ws.renderer.peak_distance_text(at + 200) == "3:20 after the peak"
    assert ws.renderer.peak_distance_text(at - 65) == "1:05 before the peak"
    ws.renderer.draw_peak(None)
    assert "_peak" not in items and ws.renderer.peak_distance_text(500.0) == ""
    ws.close()
    app.processEvents()
