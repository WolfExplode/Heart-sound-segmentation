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


def test_stems_add_up_to_the_recording():
    truth, rest, spans = _recording(noise=0.2)
    x = truth["S1"] + truth["S2"] + rest
    out = stems.separate(x, SR, spans)
    assert set(out) == set(stems.STEMS)
    np.testing.assert_allclose(sum(out.values()), x, atol=1e-5)


def test_each_sound_lands_in_its_own_stem():
    truth, rest, spans = _recording(noise=0.1)
    out = stems.separate(truth["S1"] + truth["S2"] + rest, SR, spans)
    assert _sdr(truth["S1"], out["S1"]) > 12
    assert _sdr(truth["S2"], out["S2"]) > 10
    assert _sdr(rest, out["rest"]) > 6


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
    np.testing.assert_allclose(sum(out.values()), x, atol=1e-5)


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
    np.testing.assert_allclose(sum(written), x, atol=1e-5)
