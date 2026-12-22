"""pcg.batch: filename BPM tags, BPM rename, input collection, run settings."""
import numpy as np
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
