"""Decoding four-state probabilities into beats."""
from __future__ import annotations

import numpy as np
import pytest

from pcg.engine.cycle_path import decode_cycles


def _centers(log_probs):
    """S1 and S2 centers of every beat."""
    return decode_cycles(log_probs).reshape(-1, 2, 2).mean(axis=2).T


def _log_probs(states, confidence: float = 0.9) -> np.ndarray:
    p = np.full((len(states), 4), (1.0 - confidence) / 3.0)
    p[np.arange(len(states)), states] = confidence
    return np.log(p)


def _cycles(lengths, systole: int = 20):
    """One cycle per length, in frames: S1 10, systole, S2 8, then diastole."""
    states = []
    for n in lengths:
        states += [0] * 10 + [1] * systole + [2] * 8 + [3] * (n - 18 - systole)
    return np.array(states)


def test_finds_every_beat_and_its_s2():
    lengths = [80, 82, 85, 83, 80, 78, 80, 81]
    s1, s2 = _centers(_log_probs(_cycles(lengths)))
    onsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    assert s1 == pytest.approx(onsets + 5, abs=0.51)
    assert s2[:-1] == pytest.approx(onsets[:-1] + 34, abs=0.51)
    assert np.isnan(s2[-1])


def test_state_edges_match_the_probabilities():
    edges = decode_cycles(_log_probs(_cycles([80] * 6)))
    onsets = np.arange(5)[:, None] * 80
    assert edges[:-1] == pytest.approx(onsets + [0, 10, 30, 38], abs=1.0)


def test_s2s_read_as_extra_s1s_do_not_double_the_rate():
    states = _cycles([80] * 20, systole=22)
    log_probs = _log_probs(states)
    s2_frames = np.flatnonzero(states == 2)
    log_probs[s2_frames] = np.log([0.55, 0.02, 0.41, 0.02])  # S2 looks slightly more like an S1
    s1, _ = _centers(log_probs)
    assert s1 == pytest.approx(np.arange(20) * 80 + 5, abs=1.0)


def test_true_fast_rhythm_is_kept():
    s1, _ = _centers(_log_probs(_cycles([36] * 40, systole=12)))
    assert len(s1) == 40


def test_beats_resume_after_a_long_silence():
    states = np.concatenate([_cycles([80] * 5), np.full(600, 3), _cycles([80] * 5)])
    s1, s2 = _centers(_log_probs(states))
    assert s1 == pytest.approx(np.r_[np.arange(5) * 80, 1000 + np.arange(5) * 80] + 5, abs=1.0)
    assert np.isnan(s2[4])  # no cycle spans the silence


@pytest.mark.parametrize("states", [np.empty(0, dtype=int), np.full(500, 3), np.zeros(3, dtype=int)])
def test_recordings_without_a_rhythm(states):
    s1, s2 = _centers(_log_probs(states))
    assert len(s1) == len(s2) <= 1
