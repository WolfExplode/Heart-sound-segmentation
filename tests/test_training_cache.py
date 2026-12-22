"""The training cache must notice edited labels and changed preprocessing."""
from __future__ import annotations

import os

from training import datasets


def test_cache_key_changes_with_audio_labels_and_preprocessing(tmp_path, monkeypatch):
    wav, label = tmp_path / "a.wav", tmp_path / "a.annotation.json"
    wav.write_bytes(b"1234")
    label.write_text("one")
    keys = [datasets._cache_key("manual", wav, label)]
    assert datasets._cache_key("manual", wav, label) == keys[0]
    label.write_text("two")
    keys.append(datasets._cache_key("manual", wav, label))
    os.utime(wav, ns=(1, 1))
    keys.append(datasets._cache_key("manual", wav, label))
    monkeypatch.setattr(datasets, "_preprocessing_version", lambda: "changed")
    keys.append(datasets._cache_key("manual", wav, label))
    assert len(set(keys)) == 4
