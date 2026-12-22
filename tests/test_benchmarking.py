"""Benchmark scoring and the fixed manual split."""
from __future__ import annotations

import numpy as np

from benchmarking import split
from benchmarking.run_benchmark import _cohort, _failed_counts
from benchmarking.scoring import filter_to_windows, score_file
from pcg import annotation as an


def _score_brute_force(ref, pred, opposite, tol):
    used, tp, flip = set(), 0, 0
    for r in ref:
        near = [(abs(p - r), -j) for j, p in enumerate(pred) if j not in used and abs(p - r) <= tol]
        if near:
            used.add(-min(near)[1])
            tp += 1
        else:
            flip += any(abs(p - r) <= tol for p in opposite)
    return {"tp": tp, "fn": len(ref) - tp, "fp": len(pred) - len(used), "flip": flip}


def test_score_file_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(50):
        ref, pred, opposite = (sorted(rng.uniform(0, 10, n).tolist()) for n in (30, 35, 20))
        assert score_file(ref, pred, opposite, (0.1,))[0.1] == _score_brute_force(ref, pred, opposite, 0.1)


def test_filter_to_windows_matches_brute_force():
    rng = np.random.default_rng(4)
    starts = rng.uniform(0, 10, 20)
    windows = [(a, a + w) for a, w in zip(starts, rng.uniform(0, 0.5, 20))]
    centers = rng.uniform(-1, 12, 300).tolist()
    assert filter_to_windows(centers, windows) == [c for c in centers if any(a <= c <= b for a, b in windows)]


def test_failed_analysis_counts_every_beat_as_missed():
    failed = {"failed": True, **_failed_counts({"s1": [1.0, 2.0, 3.0]})}
    perfect = {"failed": False, "s1": {str(t): v for t, v in score_file([1.0], [1.0], []).items()}}
    out = _cohort([failed, perfect], "s1")
    assert out["failed"] == 1 and out["files"] == 2
    assert out["s1"]["0.1"]["fn"] == 3
    assert out["s1"]["0.1"]["mean_file_f1"] == 50.0 and out["s1"]["0.1"]["worst_file_f1"] == 0.0


def test_committed_split_is_disjoint():
    s = split.load_split()
    assert s["train"] and s["held_out"] and not set(s["train"]) & set(s["held_out"])


def test_assigning_new_recordings_never_moves_old_ones_or_splits_a_source():
    old = {"train": ["0a", "0b"], "held_out": ["0c"]}
    items = [("0a", "alice"), ("0b", "bob"), ("0c", "carol"), ("0d", "alice"), ("0e", "carol"), ("0f", "dan"), ("10", "dan")]
    new = split.assign_new(old, items)
    assert set(old["train"]) <= set(new["train"]) and set(old["held_out"]) <= set(new["held_out"])
    assert "0d" in new["train"] and "0e" in new["held_out"]
    assert ("0f" in new["train"]) == ("10" in new["train"])


def test_split_follows_audio_not_filenames(tmp_path, monkeypatch):
    def pair(folder, name, fp):
        folder.mkdir(exist_ok=True)
        wav = folder / f"{name}.wav"
        wav.touch()
        an.save(an.Annotation(fp, 1.0, wav.name), an.sidecar_path(wav))
        return wav, an.sidecar_path(wav)

    monkeypatch.setattr(split, "load_split", lambda: {"train": ["aa"], "held_out": ["bb"]})
    trained = pair(tmp_path / "x", "@alice one [renamed 80bpm]", "aa")
    same_source, other = pair(tmp_path / "x", "@alice two", "bb"), pair(tmp_path / "x", "@bob", "cc")
    pairs = [trained, same_source, other]
    assert split.training_pairs(pairs) == [trained]
    assert split.held_out_annotations(pairs) == {same_source[1], other[1]}
    assert split.unseen_source_annotations(pairs) == {other[1]}

    assert not split.is_excluded(other[1])
    (tmp_path / "x" / "do not benchmark using these files").touch()
    assert split.is_excluded(other[1])
