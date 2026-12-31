import numpy as np
import pytest

from pcg import stems
from pcg.annotation import Span

SR = 4000


def _burst(freq, sec):
    t = np.arange(int(sec * SR)) / SR
    return np.sin(2 * np.pi * freq * t) * np.hanning(len(t))


def _recording(seconds=30, noise=0.0):
    rng = np.random.default_rng(0)
    truth = {k: np.zeros(seconds * SR) for k in ("S1", "S2")}
    spans = []
    for t in np.arange(0.5, seconds - 1, 0.8):
        for kind, freq, sec, amp, at in (("S1", 60, 0.12, 1.0, t), ("S2", 110, 0.08, 0.6, t + 0.3)):
            i = int(at * SR)
            y = _burst(freq, sec) * amp * rng.uniform(0.8, 1.2)
            truth[kind][i : i + len(y)] += y
            spans.append(Span(kind, at, at + sec))
    rest = noise * rng.normal(size=seconds * SR)
    return truth, rest, spans


def _sdr(ref, est):
    return 10 * np.log10(np.sum(ref**2) / np.sum((ref - est) ** 2))


def _without_filling(x, split):
    return x - split.sounds["S1"] - split.sounds["S2"]


def test_equal_volumes_give_the_recording_and_only_the_hole_of_a_missing_sound_is_filled():
    truth, rest, spans = _recording(noise=0.2)
    x = truth["S1"] + truth["S2"] + rest
    parts = stems.split(x, SR, spans)
    np.testing.assert_allclose(stems.mix(x, parts.sounds, parts.filling, dict.fromkeys(stems.STEMS, 0.5)), x / 2)
    no_s1 = stems.mix(x, parts.sounds, parts.filling, {"S1": 0, "S2": 1, "rest": 1})
    np.testing.assert_allclose(no_s1, x - parts.sounds["S1"] + parts.filling["S1"], atol=1e-6)
    np.testing.assert_allclose(stems.separate(x, SR, spans)["rest"],
                               _without_filling(x, parts) + parts.filling["S1"] + parts.filling["S2"], atol=1e-5)


@pytest.mark.parametrize("rate", [SR, 16000])
def test_the_rest_keeps_an_even_level_through_the_beats(rate):
    """Neither a leftover of the heart nor a hole where it was."""
    truth, _, spans = _recording()
    rng = np.random.default_rng(2)
    n = 30 * rate
    x = np.interp(np.arange(n) / rate, np.arange(30 * SR) / SR, truth["S1"] + truth["S2"]) + 0.05 * rng.normal(size=n)
    for s in spans:  # a click with every beat, far above the pitch of the heart sound itself
        i = int((s.start + 0.03) * rate)
        x[i : i + rate // 100] += 0.3 * rng.normal(size=rate // 100)
    rest = stems.separate(x, rate, spans)["rest"]
    t = np.arange(n) / rate
    beat = np.zeros(n, bool)
    for s in spans:
        beat |= (t > s.start) & (t < s.end)
    inside = (t > 1) & (t < 29)
    assert abs(10 * np.log10(np.var(rest[beat & inside]) / np.var(rest[~beat & inside]))) < 1.0


def test_each_sound_lands_in_its_own_stem():
    truth, rest, spans = _recording(noise=0.1)
    x = truth["S1"] + truth["S2"] + rest
    out = stems.split(x, SR, spans)
    assert _sdr(truth["S1"], out.sounds["S1"]) > 12
    assert _sdr(truth["S2"], out.sounds["S2"]) > 10
    assert _sdr(rest, _without_filling(x, out)) > 6


def test_a_knock_on_a_beat_goes_mostly_to_the_rest():
    truth, rest, spans = _recording(noise=0.02)
    s1 = [s for s in spans if s.kind == "S1"][10]
    knock = np.zeros(len(rest))
    i = int(s1.start * SR)
    knock[i : i + 200] = 2 * _burst(500, 0.05)
    out = stems.separate(truth["S1"] + truth["S2"] + rest + knock, SR, spans)
    assert np.dot(out["rest"], knock) > 0.8 * np.dot(knock, knock)


def test_unlabelled_recording_is_all_rest():
    x = np.random.default_rng(1).normal(size=SR * 5).astype(np.float32)
    out = stems.separate(x, SR, [])
    np.testing.assert_array_equal(out["rest"], x)
    assert not out["S1"].any() and not out["S2"].any()


@pytest.mark.parametrize("cuts", [(), (10.013, 10.02, 20.5)])
def test_other_sample_rates_and_cuts_keep_the_length(cuts):
    _, _, spans = _recording()
    x = np.random.default_rng(1).normal(size=44100 * 30 + 17)
    out = stems.separate(x, 44100, spans, cuts)
    assert all(len(y) == len(x) and np.isfinite(y).all() for y in out.values())
    assert np.abs(sum(out.values()) - x)[: SR // 4].max() < 1e-5  # untouched before the first beat


def test_command_needs_only_an_annotation(tmp_path):
    import soundfile as sf

    from pcg import annotation, audio
    from pcg.cli import main

    truth, rest, spans = _recording(seconds=10, noise=0.05)
    x = 0.3 * (truth["S1"] + truth["S2"] + rest)
    path = tmp_path / "rec.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    fp = audio.fingerprint(path)
    annotation.save(annotation.Annotation(fp, 10.0, path.name, tuple(spans)), tmp_path / f"rec{annotation.SUFFIX}")
    assert main(["--library", str(tmp_path / "lib"), "separate", str(path), "-o", str(tmp_path / "out")]) == 0
    written = [sf.read(tmp_path / "out" / f"{k}.wav")[0] for k in stems.STEMS]
    expected = stems.separate(x, SR, spans)
    for name, y in zip(stems.STEMS, written):
        np.testing.assert_allclose(y, expected[name], atol=1e-4)
