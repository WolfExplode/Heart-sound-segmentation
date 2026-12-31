"""``pcg label``: one step from a selected file to one with its BPM inside and in its name."""
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, audio, batch, cli, embed, label

BPM = {"start_bpm": 72.0, "min_bpm": 60.0, "max_bpm": 90.0}


def _wav(path, seconds=2, seed=0):
    sf.write(str(path), np.random.default_rng(seed).normal(0, 0.1, 4000 * seconds), 4000)
    return path


def _opus(path):
    wav = _wav(path.with_suffix(".wav"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-ac", "2", "-c:a", "libopus", str(path)], check=True)
    wav.unlink()
    return path


@pytest.fixture
def lib(tmp_path):
    return analysis.Library(tmp_path / "library")


@pytest.fixture
def engine(monkeypatch):
    """Stands in for the engine; lists the jobs it was given."""
    jobs = []

    def run(group, settings, lib, on_progress=None, on_done=None):
        for job in group:
            jobs.append((job, settings.channel))
            on_done(batch.JobResult(job.path, True, ["x"], [BPM], [False], [[]]))

    monkeypatch.setattr(batch, "run", run)
    monkeypatch.setattr(embed, "embed", lambda path, lib: (bool(lib.fingerprints.get(path)), ""))
    return jobs


def test_a_new_recording_is_analyzed_embedded_and_renamed(tmp_path, lib, engine, monkeypatch):
    [r] = label.label([_wav(tmp_path / "rec.wav")], lib)
    assert (r.path.name, r.analyzed, r.problems) == ("rec [72,60-90bpm].wav", True, [])
    assert r.path.exists() and not r.old.exists()
    monkeypatch.setattr(audio, "identify", lambda path: pytest.fail("hashed again under its new name"))
    assert lib.fingerprints.get(r.path)


@pytest.mark.parametrize("reasons, runs", [([], 0), (["engine code or model weights changed"], 1)])
def test_only_a_stale_analysis_is_made_again_with_its_own_settings(tmp_path, lib, engine, monkeypatch, reasons, runs):
    path = _wav(tmp_path / "rec.wav")
    [saved] = analysis.build(path, fingerprint=lib.fingerprints.get(path), run_settings={"analysis_start_sec": 0.5})
    saved.channel, saved.summary["bpm"] = "left", BPM
    lib.save(saved)
    monkeypatch.setattr(analysis, "stale_reasons", lambda a, *args: list(reasons))
    [r] = label.label([path], lib)
    assert r.analyzed == bool(runs) and r.path.name == "rec [72,60-90bpm].wav"
    assert [(job.start_sec, channel) for job, channel in engine] == [(0.5, "left")] * runs


def test_problems_are_reported_and_do_not_stop_the_rest(tmp_path, lib, engine, monkeypatch, capsys):
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav", seed=1)
    monkeypatch.setattr(embed, "embed", lambda path, lib: (path.name != "a.wav", "it has a synopsis"))
    assert cli.main(["--library", str(lib.root), "label", str(a), str(b)]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM a [72,60-90bpm].wav" in out and "curve not embedded: it has a synopsis" in out
    assert "ok      b [72,60-90bpm].wav" in out


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_a_new_recording_is_decoded_once(tmp_path, lib, monkeypatch):
    path = _opus(tmp_path / "rec.mka")
    expected, alone = audio.load(path), audio.fingerprint(path)
    decodes, real = [], audio._decode_ffmpeg
    monkeypatch.setattr(audio, "_decode_ffmpeg", lambda p: decodes.append(p) or real(p))
    seen = []
    monkeypatch.setattr(analysis, "build", lambda *a, decoded, **kw: seen.append(decoded) or [])
    batch.run([batch.Job(str(path))], batch.RunSettings(), lib)
    assert len(decodes) == 1
    assert np.array_equal(seen[0].samples, expected.samples) and seen[0].sample_rate == expected.sample_rate
    assert lib.fingerprints.lookup(path) == alone


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_decoding_leaves_no_temporary_file(tmp_path, monkeypatch):
    path = _opus(tmp_path / "rec.mka")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(audio.tempfile, "tempdir", str(temp))
    audio.load(path)
    (tmp_path / "bad.mka").write_bytes(b"not audio")
    with pytest.raises(audio.AudioError):
        audio.load(tmp_path / "bad.mka")
    assert not list(temp.iterdir())
