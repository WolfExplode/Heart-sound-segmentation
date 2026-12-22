"""Heuristic-free LearnedDetector implementing the unified BeatDetector seam."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.special import expit, logit

from ...config import DecoderConfig, TimelineConfig
from ...models import ModelBundle
from ...types import (
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    PeakType,
    ProposalSet,
)
from .cycle_dp import center_selected_s1, decode_cycles, drop_doubled_beats
from .features import frame_peak_features
from .lenses import score_candidates
from .s2_placer import place_s2_in_cycles


class LearnedDetector:
    """Primary ML BeatDetector: scoring lenses -> cycle sequence DP -> learned S2 placer."""

    name = "learned"
    uses_frame_model = True

    def __init__(
        self,
        config: DecoderConfig = DecoderConfig(),
        timeline_config: TimelineConfig = TimelineConfig(),
        models: Optional[ModelBundle] = None,
    ):
        self.config = config
        self.timeline_config = timeline_config
        self.models = models if models is not None else ModelBundle.default()

    def detect(
        self,
        signal: ConditionedSignal,
        proposals: ProposalSet,
    ) -> DetectionResult:
        peaks = proposals.candidates
        sr = signal.sample_rate
        if len(peaks) < 2:
            return DetectionResult(
                detector_name=self.name,
                s1_peaks=peaks.copy(),
                s1_s2_pairs=(),
                attributions={},
                candidates=peaks.copy(),
                frame_probs=proposals.frame_probs,
                learned_phase=True,
            )

        times = peaks.astype(np.float64) / float(sr)
        scores, lens_outputs = score_candidates(signal, proposals, self.config, self.models)
        mask = decode_cycles(times, scores, self.config)
        ev_mat, _ = frame_peak_features(times, proposals.frame_probs, signal.frame_rate)
        if proposals.frame_probs is not None:
            p_s1, p_s2 = np.clip(np.nan_to_num(ev_mat[:, :2]), 1e-3, 1.0 - 1e-3).T
            mask = drop_doubled_beats(times, mask, logit(p_s1) - logit(p_s2), self.config)
        selected_raw = peaks[mask]
        selected = center_selected_s1(
            selected_raw, proposals.envelope_peaks, sr, self.config.center_snap_max_sec,
        )
        selected = np.unique(selected).astype(np.int64)

        pairs = place_s2_in_cycles(selected, signal, proposals, self.config, self.models.s2_model)

        # Build structured numeric attributions (zero English prose)
        s1_probs = expit(scores)
        injected_set = {int(x) for x in proposals.frame_injected.tolist()}

        paired_s1 = {s1 for s1, _ in pairs}
        paired_s2 = {s2 for _, s2 in pairs}
        selected_set = {int(x) for x in selected.tolist()}
        raw_to_centered = {int(r): int(c) for r, c in zip(selected_raw.tolist(), selected.tolist())}

        attributions: Dict[int, BeatAttribution] = {}
        for i, pk_raw in enumerate(peaks.tolist()):
            pk = int(pk_raw)
            target_pk = raw_to_centered.get(pk, pk)
            is_s1 = target_pk in selected_set and mask[i]
            is_s2 = (not is_s1) and (pk in paired_s2)
            if is_s1:
                pt = PeakType.S1_PAIRED if target_pk in paired_s1 else PeakType.LONE_S1
            elif is_s2:
                pt = PeakType.S2_PAIRED
            else:
                pt = PeakType.NOISE

            s1_p = float(s1_probs[i])
            raw_s2 = float(ev_mat[i, 1]) if np.isfinite(ev_mat[i, 1]) else 0.0
            s2_p = raw_s2 if is_s2 else (min(raw_s2, 1.0 - s1_p) if not is_s1 else 0.0)
            noise_p = max(0.0, 1.0 - s1_p - s2_p) if (not is_s1 and not is_s2) else max(0.0, 1.0 - (s1_p if is_s1 else s2_p))

            lens_tuple = tuple((name, round(float(arr[i]), 4)) for name, arr in lens_outputs.items())
            attributions[target_pk] = BeatAttribution(
                sample=target_pk,
                peak_type=pt,
                s1_prob=s1_p,
                s2_prob=s2_p,
                noise_prob=noise_p,
                selected_s1=is_s1,
                source="frame_injected" if pk in injected_set else "measured",
                lens_scores=lens_tuple,
            )

        # Ensure regressed S2 positions (which can lie between candidate peaks) also have clean attributions
        for _, s2_idx in pairs:
            if s2_idx not in attributions:
                f_idx = int(np.clip(round(s2_idx * signal.frame_rate / float(sr)), 0, len(proposals.frame_probs) - 1)) if proposals.frame_probs is not None else 0
                s2_p = float(proposals.frame_probs[f_idx, 2]) if proposals.frame_probs is not None else 0.8
                attributions[s2_idx] = BeatAttribution(
                    sample=s2_idx,
                    peak_type=PeakType.S2_PAIRED,
                    s1_prob=0.0,
                    s2_prob=s2_p,
                    noise_prob=max(0.0, 1.0 - s2_p),
                    selected_s1=False,
                    source="measured",
                    lens_scores=(("s2_regressed", round(s2_p, 4)),),
                )

        return DetectionResult(
            detector_name=self.name,
            s1_peaks=selected,
            s1_s2_pairs=tuple(pairs),
            attributions=attributions,
            candidates=peaks.copy(),
            frame_probs=proposals.frame_probs,
            learned_phase=True,
        )
