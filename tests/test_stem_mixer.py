"""Stems are mixed on output only, and follow the labels on screen."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from pcg.analysis import Library
from pcg.annotation import Span
from pcg.app.audio import SOURCE_FILTERED, SOURCE_ORIGINAL, SOURCE_STEMS, Player
from pcg.app.state import Settings
from pcg.app.workspace import Workspace
from pcg.stems import Split

SR = 4000
UNITY = {"S1": 1.0, "S2": 1.0, "rest": 1.0}


def render(player, frames):
    out = np.empty((frames, 1), np.float32)
    player._callback(out, frames, None, None)
    return out[:, 0]


@pytest.fixture
def player():
    p = Player()
    p.set_audio(np.full(1000, 1.0, np.float32), 1000)
    p.set_stems(Split({"S1": np.full(1000, 0.5, np.float32), "S2": np.full(1000, 0.3, np.float32)},
                      {"S1": np.full(1000, 0.1, np.float32), "S2": np.zeros(1000, np.float32)}))
    p.source = SOURCE_STEMS
    return p


@pytest.mark.parametrize("gains, heard", [
    (UNITY, 1.0), ({"S1": 1, "S2": 0, "rest": 0}, 0.5), ({"S1": 0, "S2": 0, "rest": 1}, 0.3),
    ({"S1": 0.5, "S2": 2, "rest": 0}, 0.85), ({"S1": 4, "S2": 1, "rest": 1}, 1.0),
])
def test_playback_mixes_the_stems(player, gains, heard):
    player.set_stem_gains(gains)
    np.testing.assert_allclose(render(player, 100)[10:], heard, rtol=1e-6)
    np.testing.assert_array_equal(player.samples(), np.ones(1000))


def test_a_volume_change_fades_in(player):
    render(player, 100)
    player.set_stem_gains({**UNITY, "rest": 0})
    out = render(player, 100)
    assert out[0] == pytest.approx(1.0) and out[-1] == pytest.approx(0.8)
    assert np.abs(np.diff(out)).max() < 0.05


def test_source_switch_skips_what_is_not_ready():
    p = Player()
    p.set_audio(np.ones(10, np.float32), 1000)
    assert p.toggle_source() == SOURCE_ORIGINAL
    p.set_filtered(np.ones(10, np.float32))
    assert [p.toggle_source() for _ in range(2)] == [SOURCE_FILTERED, SOURCE_ORIGINAL]
    nothing = {"S1": np.zeros(10), "S2": np.zeros(10)}
    p.set_stems(Split(nothing, nothing))
    assert [p.toggle_source() for _ in range(3)] == [SOURCE_FILTERED, SOURCE_STEMS, SOURCE_ORIGINAL]
    p.set_audio(np.ones(20, np.float32), 1000)
    assert not p.has(SOURCE_STEMS)


@pytest.fixture
def ws(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    w = Workspace(settings, Library(tmp_path / "library"))
    w.show()
    x = np.random.default_rng(0).normal(size=SR * 10).astype(np.float32)
    w.player.set_audio(x, SR)
    w.analysis = SimpleNamespace()
    w.algo_spans = tuple(
        Span(k, t + d, t + d + 0.1) for t in np.arange(0.5, 9, 0.8) for k, d in (("S1", 0.0), ("S2", 0.3)))
    yield w
    w.analysis = None
    w.close()
    app.processEvents()


def settle(mixer):
    end = time.monotonic() + 20
    while mixer._running and time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    assert not mixer._running


def test_mixer_splits_plays_and_follows_the_labels(ws):
    mixer = ws.stem_mixer
    assert not mixer.isVisible()
    mixer.button.setChecked(True)
    settle(mixer)
    assert mixer.isVisible() and ws.player.source == SOURCE_STEMS
    before = ws.player._split.sounds["S2"]
    ws.algo_spans = tuple(s for s in ws.algo_spans if s.kind == "S1")
    mixer.refresh()
    settle(mixer)
    assert before.any() and not ws.player._split.sounds["S2"].any()
    same = ws.player._split
    mixer.refresh()
    assert not mixer._running and ws.player._split is same
    mixer.button.setChecked(False)
    assert ws.player.source == SOURCE_ORIGINAL


def test_solo_mute_and_volume(ws):
    mixer = ws.stem_mixer
    assert mixer.gains() == UNITY
    mixer.strips["S1"].solo.setChecked(True)
    assert mixer.gains() == {"S1": 1.0, "S2": 0.0, "rest": 0.0}
    mixer.strips["S1"].mute.setChecked(True)
    assert mixer.gains()["S1"] == 0.0
    mixer.reset()
    mixer.strips["rest"].slider.setValue(-40)
    mixer.strips["S2"].slider.setValue(6)
    assert mixer.gains() == {"S1": 1.0, "S2": pytest.approx(10 ** 0.3), "rest": 0.0}


def test_stems_of_a_closed_recording_are_dropped(ws):
    mixer = ws.stem_mixer
    mixer.button.setChecked(True)
    assert mixer._running
    mixer.clear_recording()
    ws.player.clear()
    settle(mixer)
    assert not ws.player.has(SOURCE_STEMS)
