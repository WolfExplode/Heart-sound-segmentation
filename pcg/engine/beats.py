"""Beat detection: FrameNet's four-state probabilities to beats and the state timeline."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import DecoderConfig
from .cycle_path import decode_cycles
from .types import BeatAttribution, ConditionedSignal, DetectionResult, PeakType, StateSpan, StateTimeline

_NEAR_SEC = 0.05
_TYPICAL_SEC = (0.22, 0.08, 0.40)  # systole, S2 and diastole, for a recording without one complete cycle


def _audible(s1: int, s2: int, signal: ConditionedSignal, cfg: DecoderConfig) -> bool:
    """FrameNet infers S2 from rhythm even in silence, so the envelope must rise there too."""
    reach = int(round(_NEAR_SEC * signal.sample_rate))
    s1_level, s2_level = (float(signal.envelope[max(0, i - reach) : i + reach + 1].max()) for i in (s1, s2))
    return (
        s2_level > cfg.s2_audible_floor_ratio * float(signal.noise_floor[s2])
        and s2_level > cfg.s2_audible_s1_ratio * s1_level
    )


def _confidence(sounds: np.ndarray, state_probs: np.ndarray) -> float:
    """Mean probability of the decoded state minus that of the opposite one (S1 and S2 swapped), 1 at best."""
    complete = np.flatnonzero(np.isfinite(sounds[:, 2]))
    if len(complete) == 0:
        return 0.0
    edges = np.column_stack([sounds[complete], sounds[complete + 1, 0]]).astype(np.int64)
    frames = np.concatenate([np.arange(a, b) for a, b in edges[:, [0, -1]]])
    states = np.repeat(np.tile(np.arange(4), len(edges)), np.diff(edges, axis=1).ravel())
    return float(np.mean(state_probs[frames, states] - state_probs[frames, (states + 2) % 4]))


def _state_edges(sounds: np.ndarray, signal: ConditionedSignal) -> np.ndarray:
    """``(n_beats, 5)`` samples at which each beat's S1, systole, S2 and diastole start, and its cycle ends.

    A beat that does not start a complete cycle gets the recording's median state lengths.
    """
    x = sounds * (signal.sample_rate / signal.frame_rate)
    following = np.append(x[1:, 0], np.nan)
    lengths = np.column_stack([x[:, 2] - x[:, 1], x[:, 3] - x[:, 2], following - x[:, 3]])
    complete = np.isfinite(lengths).all(axis=1)
    systole, s2, diastole = (
        np.median(lengths[complete], axis=0) if complete.any() else np.multiply(_TYPICAL_SEC, signal.sample_rate)
    )
    missing = np.isnan(x[:, 2])
    x[missing, 2] = x[missing, 1] + systole
    x[missing, 3] = x[missing, 2] + s2
    following[-1] = x[-1, 3] + diastole
    edges = np.minimum(np.column_stack([x, following]), following[:, None])
    return np.clip(np.rint(edges), 0, signal.n_samples).astype(np.int64)


def detect_beats(
    signal: ConditionedSignal, state_probs: np.ndarray, cfg: DecoderConfig = DecoderConfig(),
) -> DetectionResult:
    """Decode FrameNet's ``(T, 4)`` state probabilities into beats, marking each S2 that cannot be heard."""
    rate, frame_rate = signal.sample_rate, signal.frame_rate
    sounds = decode_cycles(np.log(np.maximum(state_probs, 1e-12)), frame_rate, cfg)
    if len(sounds) == 0:
        return DetectionResult(np.empty(0, dtype=np.int64), (), {}, state_probs)
    edges = _state_edges(sounds, signal)
    s1 = (edges[:, 0] + edges[:, 1]) // 2
    s2 = np.minimum((edges[:, 2] + edges[:, 3]) // 2, signal.n_samples - 1)
    heard = [
        bool(decoded and _audible(a, b, signal, cfg))
        for a, b, decoded in zip(s1.tolist(), s2.tolist(), np.isfinite(sounds[:, 2]))
    ]
    pairs: List[Tuple[int, int]] = [(a, b) for a, b, ok in zip(s1.tolist(), s2.tolist(), heard) if ok]

    reach = int(round(_NEAR_SEC * frame_rate))
    attributions: Dict[int, BeatAttribution] = {}

    def attribute(sample: int, kind: PeakType, column: int) -> None:
        frame = int(sample * frame_rate / rate)
        near = state_probs[max(0, frame - reach) : frame + reach + 1]
        p = float(near[:, column].max()) if len(near) else 0.0
        attributions[sample] = BeatAttribution(
            sample=sample,
            peak_type=kind,
            s1_prob=p if column == 0 else 0.0,
            s2_prob=p if column == 2 else 0.0,
            noise_prob=1.0 - p,
            selected_s1=column == 0,
        )

    for beat, ok in zip(s1.tolist(), heard):
        attribute(beat, PeakType.S1_PAIRED if ok else PeakType.LONE_S1, 0)
    for _, beat in pairs:
        attribute(beat, PeakType.S2_PAIRED, 2)

    timeline = None
    if len(edges) >= 2:
        timeline = StateTimeline(signal.n_samples, rate, tuple(
            StateSpan(start, end, state, source="nominal_s2" if state == "S2" and not ok else "measured")
            for row, ok in zip(edges.tolist(), heard)
            for start, end, state in zip(row, row[1:], ("S1", "systole", "S2", "diastole"))
            if end > start
        ))
    return DetectionResult(s1, tuple(pairs), attributions, state_probs, timeline, _confidence(sounds, state_probs))


def join_detections(parts: Sequence[DetectionResult], pieces: Sequence[ConditionedSignal]) -> DetectionResult:
    """The beats of each piece of a cut recording, on the clock of the whole recording."""
    if len(parts) == 1:
        return parts[0]
    lengths = [p.n_samples for p in pieces]
    starts = np.r_[0, np.cumsum(lengths)[:-1]].tolist()
    shifted = list(zip(parts, starts))
    spans = tuple(
        replace(s, start=s.start + at, end=s.end + at)
        for d, at in shifted if d.timeline is not None for s in d.timeline.spans
    )
    cycles = np.array([max(0, len(d.s1_peaks) - 1) for d in parts])
    return DetectionResult(
        s1_peaks=np.concatenate([d.s1_peaks + at for d, at in shifted]).astype(np.int64),
        s1_s2_pairs=tuple((a + at, b + at) for d, at in shifted for a, b in d.s1_s2_pairs),
        attributions={
            sample + at: replace(beat, sample=sample + at)
            for d, at in shifted for sample, beat in d.attributions.items()
        },
        state_probs=np.concatenate([d.state_probs for d in parts]),
        timeline=StateTimeline(sum(lengths), pieces[0].sample_rate, spans) if spans else None,
        confidence=float(np.average([d.confidence for d in parts], weights=cycles)) if cycles.any() else 0.0,
    )
