"""Beat detection: FrameNet's four-state probabilities to S1 and S2 beats."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import DecoderConfig
from .cycle_path import decode_cycles
from .types import BeatAttribution, ConditionedSignal, DetectionResult, PeakType

_NEAR_SEC = 0.05


def _audible(s1: int, s2: int, signal: ConditionedSignal, cfg: DecoderConfig) -> bool:
    """FrameNet infers S2 from rhythm even in silence, so the envelope must rise there too."""
    reach = int(round(_NEAR_SEC * signal.sample_rate))
    s1_level, s2_level = (float(signal.envelope[max(0, i - reach) : i + reach + 1].max()) for i in (s1, s2))
    return (
        s2_level > cfg.s2_audible_floor_ratio * float(signal.noise_floor[s2])
        and s2_level > cfg.s2_audible_s1_ratio * s1_level
    )


def detect_beats(
    signal: ConditionedSignal, state_probs: np.ndarray, cfg: DecoderConfig = DecoderConfig(),
) -> DetectionResult:
    """Decode FrameNet's ``(T, 4)`` state probabilities into beats, keeping only audible S2s."""
    rate, frame_rate = signal.sample_rate, signal.frame_rate
    s1_frames, s2_frames = decode_cycles(np.log(np.maximum(state_probs, 1e-12)), frame_rate, cfg)
    last = max(0, signal.n_samples - 1)
    s1 = np.minimum(np.rint(s1_frames * rate / frame_rate), last).astype(np.int64)
    pairs: List[Tuple[int, int]] = [
        (int(beat), min(last, int(round(s2 * rate / frame_rate))))
        for beat, s2 in zip(s1, s2_frames) if np.isfinite(s2)
    ]
    pairs = [(a, b) for a, b in pairs if _audible(a, b, signal, cfg)]

    reach = int(round(_NEAR_SEC * frame_rate))
    paired = {a for a, _ in pairs}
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

    for beat in s1.tolist():
        attribute(beat, PeakType.S1_PAIRED if beat in paired else PeakType.LONE_S1, 0)
    for _, s2 in pairs:
        attribute(s2, PeakType.S2_PAIRED, 2)
    return DetectionResult(
        s1_peaks=s1, s1_s2_pairs=tuple(pairs),
        attributions=attributions, state_probs=state_probs,
    )
