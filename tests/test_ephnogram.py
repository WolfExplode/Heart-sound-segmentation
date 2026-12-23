"""The ECG reference must mark R waves only, and only where the ECG can be trusted."""
from __future__ import annotations

import json

import numpy as np

from benchmarking import ephnogram as eph

SR = eph.ECG_RATE


def _ecg(beats: np.ndarray, seconds: float, *, t_wave: float = 0.5, seed: int = 0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = 0.01 * np.random.default_rng(seed).standard_normal(len(t))
    for b in beats:
        x += np.exp(-0.5 * ((t - b) / 0.012) ** 2) + t_wave * np.exp(-0.5 * ((t - b - 0.28) / 0.04) ** 2)
    return x


def test_finds_r_waves_not_tall_t_waves():
    for bpm in (60, 120, 180):
        beats = np.arange(1.0, 59.0, 60.0 / bpm)
        ref = eph.ecg_reference(_ecg(beats, 60.0, t_wave=1.2 if bpm < 180 else 0.5))
        assert len(ref.r_peaks) >= 0.95 * len(beats)
        nearest = np.abs(ref.r_peaks[:, None] - beats[None, :]).min(axis=1)
        assert nearest.max() < 0.03


def test_false_beat_at_either_end_is_left_out():
    beats = np.arange(1.0, 59.0, 0.6)
    ref = eph.ecg_reference(_ecg(np.r_[0.65, beats, beats[-1] + 0.35], 60.0))
    assert ref.r_peaks[0] > 0.9 and ref.r_peaks[-1] < beats[-1] + 0.1
    assert len(ref.r_peaks) >= len(beats) - 2


def test_noisy_stretch_is_left_out():
    beats = np.arange(1.0, 89.0, 0.6)
    x = _ecg(beats, 90.0)
    noisy = slice(30 * SR, 50 * SR)
    x[noisy] += 1.5 * np.random.default_rng(1).standard_normal(20 * SR)
    ref = eph.ecg_reference(x)
    assert ref.windows
    assert not np.any((ref.r_peaks > 32) & (ref.r_peaks < 48))
    assert np.sum(ref.r_peaks < 30) > 30 and np.sum(ref.r_peaks > 50) > 40


def test_flat_or_noise_only_ecg_gives_no_reference():
    assert not eph.ecg_reference(np.zeros(60 * SR)).windows
    assert not eph.ecg_reference(np.random.default_rng(2).standard_normal(60 * SR)).windows


def test_reads_scaled_channels(tmp_path):
    n = 8000
    ecg, pcg = np.full(n, 1100, "<i2"), np.full(n, -16384, "<i2")
    np.column_stack([ecg, pcg]).tofile(tmp_path / "x.dat")
    (tmp_path / "x.hea").write_text(
        f"x 2 8000 {n}\nx.dat 16 500.0(100)/mV 0 0 0 0 0 ECG\nx.dat 16 10(0)/mV 0 0 0 0 0 PCG\n", encoding="utf-8")
    mv, sig = eph.read_record(tmp_path / "x.hea")
    assert len(mv) == SR and abs(mv[SR // 2] - 2.0) < 0.01
    assert sig.sample_rate == 8000 and np.allclose(sig.samples, -0.5)


def test_no_person_is_on_both_sides():
    split = json.loads(eph.SPLIT_FILE.read_text(encoding="utf-8"))
    assert split["development"] and split["test"] and not set(split["development"]) & set(split["test"])


def test_sound_labels_follow_the_heart_not_louder_footsteps():
    rate, rng = 600, np.random.default_rng(5)
    r = np.arange(1.0, 100.0, 0.6)
    t = np.arange(int(101 * rate)) / rate

    def bumps(at, height):
        x = np.zeros(len(t))
        for c, h in zip(at, np.broadcast_to(height, len(at))):
            lo, hi = np.searchsorted(t, [c - 0.1, c + 0.1])
            x[lo:hi] += h * np.exp(-0.5 * ((t[lo:hi] - c) / 0.02) ** 2)
        return x

    steps = np.arange(1.2, 100.0, 0.53)
    env = 0.05 + bumps(r + 0.05, 1.0) + bumps(r + 0.32, 0.6) + bumps(steps, 3.0) + 0.02 * rng.random(len(t))
    spans = eph.sound_spans(eph.EcgReference(r, [(float(r[0]), float(r[-1]))]), env, rate)

    s1 = np.array([(a + b) / 2 for a, b, k in spans if k == "S1"])
    s2 = np.array([(a + b) / 2 for a, b, k in spans if k == "S2"])
    assert len(s1) == len(r) and np.abs(s1 - r - 0.05).max() < 0.03
    assert len(s2) > 0.9 * len(r)
    assert np.abs(s2[:, None] - (r + 0.32)[None, :]).min(axis=1).max() < 0.04
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(spans, spans[1:]))


def test_inaudible_s2_is_left_unknown():
    rate = 600
    r = np.arange(1.0, 60.0, 0.6)
    t = np.arange(61 * rate) / rate
    env = 0.05 + np.exp(-0.5 * ((t[:, None] - r[None, :] - 0.05) / 0.02) ** 2).sum(axis=1)
    kinds = {k for _, _, k in eph.sound_spans(eph.EcgReference(r, [(1.0, float(r[-1]))]), env, rate)}
    assert kinds == {"S1", "unknown"}
