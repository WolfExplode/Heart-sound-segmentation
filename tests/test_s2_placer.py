"""S2 placement inside decoded cycles: FrameNet evidence against the delay regressor."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pcg.engine.config import DecoderConfig
from pcg.engine.detectors.learned import s2_placer

SR, FRAME_RATE = 1000, 100


def _place(monkeypatch, *, regressor_sec: float, s2_sec: float, prob: float, s1=(500, 1500, 2500)):
    """Place S2 in two cycles whose audible S2 comes *s2_sec* after S1."""
    n = 3000
    t = np.arange(n)
    envelope, frame_probs = np.zeros(n), np.zeros((n * FRAME_RATE // SR, 3))
    for beat in s1:
        for center in (beat, beat + s2_sec * SR):
            envelope += np.exp(-0.5 * ((t - center) / 20) ** 2)
        frame = int((beat + s2_sec * SR) * FRAME_RATE / SR)
        frame_probs[frame - 4 : frame + 5, 2] = prob
    signal = SimpleNamespace(
        envelope=envelope, sample_rate=SR, frame_rate=FRAME_RATE, noise_floor=np.full(n, 0.01),
    )
    monkeypatch.setattr(s2_placer, "build_s2_cycle_features", lambda *a, **k: SimpleNamespace(values=None, names=()))
    monkeypatch.setattr(s2_placer, "tree_scores", lambda *a, **k: np.full(len(s1) - 1, regressor_sec))
    pairs = s2_placer.place_s2_in_cycles(np.array(s1), signal, SimpleNamespace(frame_probs=frame_probs), DecoderConfig(), {})
    return [(s2 - beat) / SR for beat, s2 in pairs]


def test_confident_frame_s2_overrides_an_early_regressor(monkeypatch):
    assert _place(monkeypatch, regressor_sec=0.24, s2_sec=0.33, prob=0.9) == pytest.approx([0.33, 0.33], abs=0.011)


def test_unsure_frame_model_leaves_the_regressor_in_charge(monkeypatch):
    assert _place(monkeypatch, regressor_sec=0.30, s2_sec=0.33, prob=0.4) == pytest.approx([0.30, 0.30], abs=0.002)


def test_frame_s2_touching_the_next_s1_is_ignored(monkeypatch):
    assert _place(monkeypatch, regressor_sec=0.30, s2_sec=0.33, prob=0.9, s1=(500, 850, 1200)) == pytest.approx(
        [0.30, 0.30], abs=0.002,
    )
