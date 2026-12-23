"""Benchmark scoring and the fixed manual split."""
from __future__ import annotations

import numpy as np

from benchmarking import split
from benchmarking.ephnogram import EcgReference
from benchmarking.run_benchmark import _cohort, _eval_against_ecg, _failed_counts
from benchmarking.scoring import (
    beats_by_rate,
    bpm_errors,
    filter_to_windows,
    load_physionet2016_mat,
    score_file,
    split_circor_recordings,
    swapped_windows,
)
from pcg import annotation as an
from pcg.engine import AudioSignal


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
    perfect = {"failed": False, "s1": {str(t): v for t, v in score_file([1.0], [1.0], []).items()},
               "flagged": False, "bpm_errors": [], "swapped": (0, 0)}
    out = _cohort([failed, perfect], "s1")
    assert out["failed"] == 1 and out["files"] == 2
    assert out["s1"]["0.1"]["fn"] == 3
    assert out["s1"]["0.1"]["mean_file_f1"] == 50.0 and out["s1"]["0.1"]["worst_file_f1"] == 0.0


def test_a_sound_after_the_recording_stops_is_not_missed():
    r = np.arange(0.5, 20.0, 0.8)  # the last R wave is at 19.7 s
    silence = AudioSignal(np.zeros(int(19.75 * 2000), dtype=np.float32), 2000)
    row = _eval_against_ecg({}, EcgReference(r, [(float(r[0]), float(r[-1]))]), silence, 0.07)
    counts = row["s1"]["0.1"]
    assert counts["tp"] + counts["fn"] == len(r) - 1


def test_bpm_error_measures_rate_not_labels():
    beats = np.arange(0.0, 30.0, 0.5)  # 120 BPM
    assert np.allclose(bpm_errors(beats, beats + 0.2), 0.0)  # every S2 called S1: wrong labels, right rate
    assert np.allclose(bpm_errors(beats, beats[::2]), 60.0)
    assert bpm_errors(beats, []) == [float("inf")] * 3
    assert bpm_errors([1.0], [1.0]) == []


def test_circor_split_recognises_a_patient_with_two_ids(tmp_path):
    root = tmp_path / "training_data"
    root.mkdir()
    ids = [str(10000 + i) for i in range(1100)]
    for i in ids:
        (root / f"{i}_AV.tsv").touch()
        (root / f"{i}_AV.wav").touch()
    csv_path = tmp_path / "training_data.csv"
    csv_path.write_text("Patient ID,Additional ID\n", encoding="utf-8")
    train, test = split_circor_recordings(root)
    assert (len(train), len(test)) == (1000, 100)

    def patient(pair):
        return pair[0].stem.split("_")[0]

    # One link written on the training patient's row, one on the test patient's.
    csv_path.write_text(
        f"Patient ID,Additional ID\n{patient(train[0])},{patient(test[0])}.0\n"
        f"{patient(test[1])},{patient(train[1])}\n{patient(test[2])},nan\n", encoding="utf-8")
    train_after, test_after = split_circor_recordings(root)
    assert train_after == train and test_after == test[2:]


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


def test_swapped_windows_count_only_wrong_way_round_stretches():
    s1 = np.arange(0.0, 40.0, 0.5)
    s2 = s1 + 0.25
    assert swapped_windows(s1, s1, s2) == (0, 4)
    assert swapped_windows(s1, s2, s1) == (4, 4)
    assert swapped_windows(s1, [], []) == (0, 4)  # missed is not swapped
    half = s1 < 20
    assert swapped_windows(s1, np.where(half, s1, s2), np.where(half, s2, s1)) == (2, 4)


def test_beats_by_rate_separates_heart_rates():
    slow, fast = np.arange(0.0, 60.0, 1.0), np.arange(100.0, 130.0, 0.4)  # 60 and 150 BPM
    out = beats_by_rate(np.r_[slow, fast], slow, fast, (100, 130, 160))
    assert out["under 100"] == {"beats": 60, "found": 60, "swapped": 0}
    assert out["130-160"] == {"beats": 75, "found": 0, "swapped": 75}
    assert out["100-130"]["beats"] == out["160 and over"]["beats"] == 0


def test_physionet_labels_drop_noise_and_cut_off_sounds(tmp_path):
    from scipy.io import savemat

    states = [(1, "S1"), (201, "(N"), (401, "S1"), (601, "systole"), (1001, "S2"), (1201, "diastole"), (2001, "S1")]
    rows = np.empty((len(states), 2), dtype=object)
    for i, (start, state) in enumerate(states):
        rows[i] = start, state
    savemat(tmp_path / "x.mat", {"state_ans": rows})
    assert load_physionet2016_mat(tmp_path / "x.mat") == [
        (0.2, 0.3, "S1"), (0.3, 0.5, "systole"), (0.5, 0.6, "S2"), (0.6, 1.0, "diastole"),
    ]
