"""pcg.embed: the BPM curve inside the recording's own metadata."""
import base64
import os
import shutil
import struct
import subprocess

import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, audio, embed

RATE = 8000
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")


def _doc(seconds=20, **kw):
    t = np.arange(0.0, seconds + 1)
    return embed.document(t, 150 + 10 * np.sin(t / 5), seconds, "fp", "analysis", **kw)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "document_for", lambda path, lib, fp: _doc())
    return analysis.Library(tmp_path / "library")


def _wav(path, seconds=2):
    noise = np.random.default_rng(1).integers(-9000, 9000, RATE * seconds, dtype=np.int16)
    sf.write(str(path), noise, RATE, subtype="PCM_16")
    return path


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def _recording(tmp_path, kind):
    wav = _wav(tmp_path / "source.wav")
    if kind == ".wav":
        return wav
    out = tmp_path / f"rec{kind}"
    video = ["-f", "lavfi", "-i", "testsrc=d=2:s=64x48", "-pix_fmt", "yuv420p"] if kind in (".mp4", ".mov", ".mkv") else []
    front = ["-movflags", "+faststart"] if kind == ".mp4" else []
    _ffmpeg("-i", wav, *video, "-metadata", "title=Mine", *front, out)
    return out


def test_document_marks_unknown_and_doubtful_stretches():
    t = np.arange(0.0, 11.0)
    bpm = np.full(11, 100.0)
    bpm[8:] = np.nan
    reported = bpm.copy()
    reported[2:5] = np.nan
    doc = embed.document(t, bpm, 10, "fp", "analysis", reported=reported)
    assert doc["step"] == 0.5 and len(doc["bpm"]) == 21
    assert doc["bpm"][:15] == [100.0] * 15 and doc["bpm"][15:] == [None] * 6
    assert doc["unsure"] == [[3, 9]]
    assert (doc["start"], doc["min"], doc["max"]) == (100.0, 100.0, 100.0)
    with pytest.raises(embed.EmbedError):
        embed.document(t, np.full(11, np.nan), 10, "fp", "analysis")


@needs_ffmpeg
@pytest.mark.parametrize("kind", [".wav", ".mp4", ".m4a", ".mov", ".mkv", ".mka", ".mp3", ".flac", ".ogg", ".opus", ".aiff"])
def test_embedding_keeps_the_recording_as_it_was(tmp_path, lib, monkeypatch, kind):
    rec = _recording(tmp_path, kind)
    os.utime(rec, ns=(10**18, 10**18))
    before, tags = audio.fingerprint(rec), embed._tags(rec)
    assert embed.read(rec) is None
    assert embed.embed(rec, lib) == (True, "")
    assert embed.read(rec) == _doc()
    assert audio.fingerprint(rec) == before == lib.fingerprints.lookup(rec)
    assert rec.stat().st_mtime_ns == 10**18
    after = embed._tags(rec)
    mine = {k: v for k, v in tags.items() if k not in ("encoder", "duration")}  # FFmpeg writes these itself
    assert {k: after.get(k) for k in mine} == mine
    assert embed.embed(rec, lib) == (False, embed.ALREADY)

    size = rec.stat().st_size
    monkeypatch.setattr(embed, "document_for", lambda path, lib, fp: _doc(seconds=10))
    assert embed.embed(rec, lib) == (True, "")  # replaces the last one instead of adding to it
    assert embed.read(rec) == _doc(seconds=10)
    assert rec.stat().st_size < size or kind in (".mp3", ".flac")  # these may pad
    assert not list(tmp_path.glob(".embedding-*"))


@needs_ffmpeg
@pytest.mark.parametrize("kind", [".mp4", ".m4a", ".mov"])
def test_a_fragmented_mp4_is_joined(tmp_path, lib, kind):
    rec = tmp_path / f"pieces{kind}"
    _ffmpeg("-i", _recording(tmp_path, kind), "-map", "0", "-c", "copy",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "500000", rec)
    os.utime(rec, ns=(10**18, 10**18))
    assert embed._is_fragmented(rec)
    before = audio.fingerprint(rec)
    assert embed.embed(rec, lib) == (True, "")
    assert embed.read(rec) == _doc() and embed._tags(rec)["title"] == "Mine"
    assert not embed._is_fragmented(rec) and audio.fingerprint(rec) == before
    assert rec.stat().st_mtime_ns == 10**18 and not list(tmp_path.glob(".embedding-*"))


@needs_ffmpeg
@pytest.mark.parametrize("kind", [".ogg", ".opus"])
def test_an_ogg_cover_is_kept(tmp_path, lib, kind):
    plain, rec, png = _recording(tmp_path, kind), tmp_path / f"cover{kind}", tmp_path / "cover.png"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=s=64x48", "-frames:v", "1", png)
    data = png.read_bytes()
    block = struct.pack(">II", 3, 9) + b"image/png" + struct.pack(">6I", 0, 64, 48, 0, 0, len(data)) + data
    _ffmpeg("-i", plain, "-c", "copy", "-metadata:s:a:0",
            "METADATA_BLOCK_PICTURE=" + base64.b64encode(block).decode(), rec)
    before = embed._pictures(rec)
    assert [base64.b64decode(b) for _, b in before] == [block]
    assert embed.embed(rec, lib) == (True, "")
    assert embed.read(rec) == _doc() and embed._pictures(rec) == before


@needs_ffmpeg
def test_opus_keeps_a_synopsis_of_its_own(tmp_path, lib):
    rec = tmp_path / "rec.opus"
    _ffmpeg("-i", _wav(tmp_path / "source.wav"), "-metadata", "synopsis=From the web", rec)
    assert embed.embed(rec, lib) == (True, "")
    assert embed.read(rec) == _doc() and embed._tags(rec)["synopsis"] == "From the web"


@needs_ffmpeg
@pytest.mark.parametrize("kind", [".wav", ".mp4", ".mkv"])
def test_hours_of_bpm_fit(tmp_path, lib, monkeypatch, kind):
    rec = _recording(tmp_path, kind)
    monkeypatch.setattr(embed, "document_for", lambda path, lib, fp: _doc(seconds=3 * 3600))
    assert embed.embed(rec, lib) == (True, "")
    assert len(embed.read(rec)["bpm"]) == 3 * 3600 + 1


@needs_ffmpeg
def test_a_synopsis_of_the_users_own_is_left_alone(tmp_path, lib):
    rec = tmp_path / "rec.m4a"
    _ffmpeg("-i", _wav(tmp_path / "source.wav"), "-metadata", "synopsis=After the stairs", rec)
    data = rec.read_bytes()
    changed, why = embed.embed(rec, lib)
    assert not changed and "synopsis of its own" in why
    assert rec.read_bytes() == data


@needs_ffmpeg
@pytest.mark.parametrize("kind", [".mp4", ".mkv"])
def test_a_synopsis_that_repeats_the_description_makes_room(tmp_path, lib, kind):
    rec = tmp_path / f"rec{kind}"
    said = ["-metadata", "synopsis=From the web", "-metadata", "description=From the web"]
    _ffmpeg("-i", _wav(tmp_path / "source.wav"), *said, rec)
    assert embed.embed(rec, lib) == (True, "")
    assert embed.read(rec) == _doc() and embed._tags(rec)["description"] == "From the web"


@needs_ffmpeg
def test_a_copy_with_other_audio_is_not_used(tmp_path, lib, monkeypatch):
    rec = _recording(tmp_path, ".wav")
    data = rec.read_bytes()
    monkeypatch.setattr(embed, "_same_audio", lambda old, new, fp: False)
    changed, why = embed.embed(rec, lib)
    assert not changed and "same audio" in why
    assert rec.read_bytes() == data and not list(tmp_path.glob(".embedding-*"))


@needs_ffmpeg
def test_the_button_writes_into_files_and_names(tmp_path, lib, monkeypatch):
    from PySide6 import QtCore, QtWidgets

    from pcg.app import state
    from pcg.app.run_screen import RunScreen

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(RunScreen, "_check_status", lambda self, paths: None)
    monkeypatch.setattr(embed, "saved_bpm", lambda path, lib:
                        None if "bad" in path else {"start_bpm": 150, "min_bpm": 141, "max_bpm": 169})
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: said.append(a[-1]))
    run = RunScreen(state.Settings(), lib)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a sound")
    run.add_paths([str(_wav(tmp_path / f"{i}.wav")) for i in range(6)] + [str(bad)])

    def click():
        run.save_btn.click()
        assert run.busy() and not run.save_btn.isEnabled()
        clock = QtCore.QElapsedTimer()
        clock.start()
        while run.busy() and clock.elapsed() < 20000:
            app.processEvents()
        assert run.save_btn.isEnabled()

    click()
    named = [tmp_path / f"{i} [150,141-169bpm].wav" for i in range(6)]
    assert {r.path: r.status for r in run.rows} == {**{str(p): "saved" for p in named}, str(bad): "not saved"}
    assert all(embed.read(p) == _doc() for p in named)
    assert len(said) == 1 and "bad.wav" in said[0] and "[150" not in said[0]
    click()  # doing it again changes nothing, and only the bad one is reported
    assert [r.path for r in run.rows[:6]] == [str(p) for p in named] and len(said) == 2


@needs_ffmpeg
def test_audio_that_changed_is_noticed(tmp_path):
    for kind in (".wav", ".mp4", ".mkv"):
        rec = _recording(tmp_path, kind)
        other = tmp_path / f"other{kind}"
        _ffmpeg("-i", rec, "-t", "1", other)
        fp = audio.fingerprint(rec)
        assert embed._same_audio(rec, rec, fp) and not embed._same_audio(rec, other, fp)
