"""pcg.batch: filename BPM tags, BPM rename, input collection, run settings."""
import numpy as np
import pytest
import soundfile as sf

from pcg import analysis, annotation, batch

# --- tags ------------------------------------------------------------------------

def test_format_rounds_to_int():
    assert batch.format_bpm_tag(99.6, 80.4, 205.5) == "[100,80-206bpm]"


def test_strip_removes_current_and_legacy_tags():
    for name, clean in (("recording [100,120-206bpm]", "recording"), ("rec 120bpm", "rec"), ("rec [120bpm]", "rec"),
                        ("rec 120to206bpm", "rec"), ("rec 120 bpm", "rec"),
                        ("rec [100,120-206bpm] [90,80-150bpm]", "rec")):
        assert batch.strip_bpm_tags(name) == clean


def test_strip_preserves_legitimate_names():
    for name in ("recording", "my 4k video", "128bpm song title", "song 174bpm remix"):
        assert batch.strip_bpm_tags(name) == name


def test_rename_with_bpm_moves_annotation_sidecar(tmp_path):
    rec = tmp_path / "rec [90,80-100bpm].wav"
    sf.write(str(rec), np.zeros(100, dtype=np.int16), 4000, subtype="PCM_16")
    annotation.save(annotation.Annotation("fp", 1.0, rec.name, ()), annotation.sidecar_path(rec))
    new, why = batch.rename_with_bpm(rec, {"start_bpm": 101.4, "min_bpm": 70, "max_bpm": 140.6})
    assert why == "" and new.name == "rec [101,70-141bpm].wav" and new.exists()
    assert annotation.sidecar_path(new).exists() and not annotation.sidecar_path(rec).exists()
    assert batch.rename_with_bpm(new, {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141}) == (None, "already tagged")
    assert batch.rename_with_bpm(new, None) == (None, "no BPM result")


def test_rename_reports_a_file_in_use(tmp_path, monkeypatch):
    rec = tmp_path / "rec.wav"
    rec.write_bytes(b"")
    bpm = {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141}

    def locked(src, dst):
        exc = PermissionError(13, "in use")
        exc.winerror = 32
        raise exc

    monkeypatch.setattr(batch.os, "rename", locked)
    new, why = batch.rename_with_bpm(rec, bpm)
    assert new is None and "in use" in why and rec.exists()


def test_rename_is_undone_when_the_label_file_is_in_use(tmp_path, monkeypatch):
    rec = tmp_path / "rec.wav"
    rec.write_bytes(b"")
    sidecar = annotation.sidecar_path(rec)
    sidecar.write_text("{}")
    real = batch.os.rename

    def rename(src, dst):
        if src == sidecar:
            raise PermissionError(13, "in use")
        real(src, dst)

    monkeypatch.setattr(batch.os, "rename", rename)
    new, why = batch.rename_with_bpm(rec, {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141})
    assert new is None and "label file" in why and rec.exists() and sidecar.exists()


@pytest.mark.parametrize("without, tagged", [
    ("rec", "rec 🏃"), ("rec [93,85-184bpm]", "rec [93,85-184bpm] 🏃"), ("rec 💦", "rec 💦 🏃")])
def test_emoji_is_added_at_the_end_and_removed(without, tagged):
    assert batch.renamed_with_tag(f"{without}.mkv", "🏃", True).name == f"{tagged}.mkv"
    assert batch.renamed_with_tag(f"{tagged}.mkv", "🏃", True).name == f"{tagged}.mkv"
    assert batch.renamed_with_tag(f"{tagged}.mkv", "🏃", False).name == f"{without}.mkv"


def test_emoji_typed_by_hand_is_removed_wherever_it_is():
    for name, clean in (("168 rec💦 [164,75-167bpm]", "168 rec [164,75-167bpm]"), ("a 💦 b💦", "a b"),
                        ("rec💦⭐", "rec⭐"), ("rec🌟💦", "rec🌟"), ("💦rec", "rec")):
        assert batch.renamed_with_tag(f"{name}.mp4", "💦", False).name == f"{clean}.mp4"


def test_bpm_tag_before_an_emoji_is_replaced():
    bpm = {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141}
    for name, want in (("rec [93,85-184bpm] 🏃", "rec [101,70-141bpm] 🏃"), ("rec 🏃 [93,85-184bpm]", "rec 🏃 [101,70-141bpm]"),
                       ("rec 🏃", "rec 🏃 [101,70-141bpm]"), ("rec💦 74,73-142bpm⭐", "rec💦 [101,70-141bpm]⭐")):
        assert batch.renamed_with_bpm(f"{name}.mkv", bpm).name == f"{want}.mkv"


def test_bpm_tag_before_a_text_tag_is_replaced():
    bpm = {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141}
    assert (batch.renamed_with_bpm("rec [93,85-184bpm] after exercise ⭐.mkv", bpm).name
            == "rec [101,70-141bpm] after exercise ⭐.mkv")


@pytest.mark.parametrize("tag, has, has_not", [
    ("run", ("rec run", "run-2", "a (run) b"), ("running", "prerun", "rec")),
    ("c++ (v1.5)", ("rec c++ (v1.5)",), ("rec c",)),
    ("❤️", ("rec❤️", "rec ❤"), ("rec",)),
    ("🏃", ("rec🏃",), ("rec🏃\u200d♀️", "rec🏃🏽"))])
def test_text_tags_match_whole_words(tag, has, has_not):
    assert all(batch.has_tag(f"{n}.wav", tag) for n in has)
    assert not any(batch.has_tag(f"{n}.wav", tag) for n in has_not)
    added = batch.renamed_with_tag("rec.v2.wav", tag, True)
    assert added.name == f"rec.v2 {tag}.wav"
    assert batch.renamed_with_tag(added, tag, False).name == "rec.v2.wav"


def test_tag_problem():
    assert not any(map(batch.tag_problem, ("🏃", "after exercise", "R&B", "心音")))
    assert all(map(batch.tag_problem, ("", "a/b", "a\\b", "why?", "a:b")))


def test_emoji_rename_moves_the_recordings_own_label_file(tmp_path):
    rec, other = tmp_path / "rec.flac", tmp_path / "rec.annotation.json"
    rec.write_bytes(b"")
    other.write_text("rec.wav's labels")
    (tmp_path / "rec.flac.annotation.json").write_text("own")
    new, why = batch.rename_with_tag(rec, "💦", True)
    assert why == "" and new.exists() and other.exists()
    assert (tmp_path / "rec 💦.flac.annotation.json").read_text() == "own"
    other.unlink()
    assert batch.rename_with_tag(new, "💦", False) == (rec, "")
    assert (tmp_path / "rec.flac.annotation.json").read_text() == "own"


def test_emoji_is_kept_when_it_is_the_whole_name(tmp_path):
    rec = tmp_path / "💦.wav"
    rec.write_bytes(b"")
    new, why = batch.rename_with_tag(rec, "💦", False)
    assert new is None and why and rec.exists()


# --- inputs ------------------------------------------------------------------------

def test_collect_prefers_wav_and_recurses(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.mp3", "a.wav", "b.flac", "sub/c.wav", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    got = sorted(p.relative_to(tmp_path).as_posix() for p in batch.collect([tmp_path]))
    assert got == ["a.wav", "b.flac", "sub/c.wav"]


def test_effective_jobs_respects_parallelism():
    assert batch.RunSettings(jobs=8).effective_jobs == 8
    assert batch.RunSettings(jobs=0).effective_jobs == 1


def test_annotated_recordings_follows_renames(tmp_path):
    lib = analysis.Library(tmp_path / "lib")
    rec = tmp_path / "renamed [80,70-90bpm].wav"
    sf.write(str(rec), np.arange(200, dtype=np.int16), 4000, subtype="PCM_16")
    annotation.save(annotation.Annotation(lib.fingerprints.get(rec), 0.05, "old.wav", ()),
                    tmp_path / "old.annotation.json")
    assert batch.annotated_recordings([tmp_path], lib) == [(rec, tmp_path / "old.annotation.json")]


def test_parallel_run_fingerprints_in_workers_and_caches_them(tmp_path):
    import soundfile as sf

    from pcg import analysis, audio
    from test_engine_core import make_synthetic_pcg

    paths = []
    for i, bpm in enumerate((70.0, 90.0)):
        sig, _ = make_synthetic_pcg(15.0, bpm=bpm)
        paths.append(tmp_path / f"rec{i}.wav")
        sf.write(paths[-1], sig.samples, sig.sample_rate, subtype="PCM_16")
    lib = analysis.Library(tmp_path / "lib")
    assert all(lib.fingerprints.lookup(p) is None for p in paths)

    results = batch.run([batch.Job(str(p)) for p in paths], batch.RunSettings(jobs=2), lib)

    assert sorted(r.ok for r in results) == [True, True], [r.error for r in results]
    fresh = analysis.Library(tmp_path / "lib")  # reloads fingerprints.json from disk
    for p in paths:
        fp = audio.fingerprint(p)
        assert fresh.fingerprints.lookup(p) == fp
        assert lib.latest(fp) is not None


def test_annotated_recordings_match_audio_when_formats_share_a_name(tmp_path):
    import numpy as np
    import soundfile as sf

    from pcg import analysis, annotation, audio

    for name, level in (("rec.flac", 0.1), ("rec.wav", 0.2)):
        sf.write(tmp_path / name, np.full(800, level), 800, subtype="PCM_16")
    lib = analysis.Library(tmp_path / "lib")
    for name in ("rec.wav", "rec.flac"):
        rec = tmp_path / name
        fp = audio.fingerprint(rec)
        annotation.save(annotation.Annotation(fp, 1.0, name), annotation.new_sidecar_path(rec, fp))
    assert set(batch.annotated_recordings([tmp_path], lib)) == {
        (tmp_path / "rec.wav", tmp_path / "rec.annotation.json"),
        (tmp_path / "rec.flac", tmp_path / "rec.flac.annotation.json"),
    }
