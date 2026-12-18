"""Tests for typed, stage-scoped EngineConfig and flat-dict boundary serialization."""
from __future__ import annotations

import logging

import pytest

from pcg.engine import DEFAULT_CONFIG, DecoderConfig, EngineConfig, SignalConfig, TimelineConfig


def test_round_trip_flat_dict():
    flat = DEFAULT_CONFIG.to_dict()
    assert "detector" in flat
    assert "signal.target_sample_rate" in flat
    assert "decoder.min_rr_sec" in flat
    assert "timeline.enable_noise_repair" in flat
    assert EngineConfig.from_dict(flat) == DEFAULT_CONFIG


def test_bare_and_dotted_overrides():
    cfg = EngineConfig.from_dict({
        "detector": "heuristic",
        "analysis_start_sec": 2.5,
        "decoder.min_rr_sec": 0.22,
        "timeline": {"enable_noise_repair": False},
    })
    assert cfg.detector == "heuristic"
    assert cfg.signal.analysis_start_sec == 2.5
    assert cfg.decoder.min_rr_sec == 0.22
    assert cfg.timeline.enable_noise_repair is False
    # Untouched defaults preserved
    assert cfg.signal.target_sample_rate == SignalConfig().target_sample_rate
    assert cfg.decoder.max_lookback == DecoderConfig().max_lookback
    assert cfg.timeline.sound_nominal_sec == TimelineConfig().sound_nominal_sec


def test_unknown_key_warns_without_crashing(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = EngineConfig.from_dict({"totally_bogus_param_xyz": 123})
    assert cfg == DEFAULT_CONFIG
    assert any("totally_bogus_param_xyz" in r.message for r in caplog.records)


def test_configs_are_frozen():
    with pytest.raises(AttributeError):
        DEFAULT_CONFIG.signal.target_sample_rate = 1000  # type: ignore[misc]
