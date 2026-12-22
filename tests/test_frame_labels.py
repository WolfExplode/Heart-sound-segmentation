"""FrameNet's four-state training labels."""
import numpy as np
import pytest

pytest.importorskip("torch")

from training.train_frame_model import STATES, cycle_state_labels  # noqa: E402

S1, SYS, S2, DIA = (STATES.index(s) for s in ("S1", "systole", "S2", "diastole"))


def test_gaps_are_named_after_the_sounds_around_them():
    y = np.array([0, 1, 0, 0, 2, 0, 1])
    assert cycle_state_labels(y).tolist() == [DIA, S1, SYS, SYS, S2, DIA, S1]


def test_gap_with_a_missing_sound_or_no_neighbours_is_ignored():
    assert cycle_state_labels(np.array([1, 0, 1, -1, 0, -1])).tolist() == [S1, -1, S1, -1, -1, -1]
