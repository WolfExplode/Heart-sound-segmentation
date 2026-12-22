"""Removing S2s that were decoded as extra S1s, without halving a true fast rhythm."""
from __future__ import annotations

import numpy as np

from pcg.engine.detectors.learned.cycle_dp import drop_doubled_beats

N = 24


def _kept(first_sec: float, second_sec: float, evidence) -> np.ndarray:
    times = np.concatenate(([0.0], np.cumsum(np.tile([first_sec, second_sec], N // 2))[:-1]))
    return drop_doubled_beats(times, np.ones(N, dtype=bool), np.asarray(evidence, dtype=float))


def test_drops_every_s2_of_a_doubled_rhythm():
    assert np.array_equal(_kept(0.32, 0.46, np.tile([8.0, -2.0], N // 2)), np.tile([True, False], N // 2))


def test_keeps_a_fast_rhythm_with_equal_evidence():
    assert _kept(0.32, 0.36, np.full(N, 8.0)).all()


def test_keeps_a_fast_rhythm_with_equal_intervals():
    assert _kept(0.36, 0.36, np.tile([8.0, -2.0], N // 2)).all()


def test_only_the_doubled_stretch_is_changed():
    evidence = np.concatenate([np.full(12, 8.0), np.tile([8.0, -2.0], 6)])
    times = np.concatenate([np.arange(12) * 0.8, 12 * 0.8 + np.concatenate(([0.0], np.cumsum(np.tile([0.32, 0.46], 6))[:-1]))])
    kept = drop_doubled_beats(times, np.ones(N, dtype=bool), evidence)
    assert kept[:12].all() and kept[12::2].all() and not kept[15::2].any()
