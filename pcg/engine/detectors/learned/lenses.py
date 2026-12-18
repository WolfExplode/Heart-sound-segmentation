"""Composable scoring lenses for LearnedDetector (structured numeric attributions)."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.special import logit

from ...config import DecoderConfig
from ...models import ModelBundle, tree_scores
from ...types import ConditionedSignal, ProposalSet
from .features import FeatureTable, build_s1_features, directional_rhythm_evidence, frame_peak_features
from .fingerprint import recording_fingerprint_scores


def score_candidates(
    signal: ConditionedSignal,
    proposals: ProposalSet,
    cfg: DecoderConfig,
    models: ModelBundle,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Combine independent S1 scoring lenses and return ``(total_scores, per_lens_dict)``."""
    peaks = proposals.candidates
    n = len(peaks)
    if n == 0:
        return np.empty(0, dtype=np.float64), {}

    times = peaks.astype(np.float64) / float(signal.sample_rate)
    frame_probs = proposals.frame_probs
    ev_mat, _ = frame_peak_features(times, frame_probs, signal.frame_rate)

    lens_outputs: Dict[str, np.ndarray] = {}

    if models.s1_model is not None:
        ftable: FeatureTable = build_s1_features(
            peaks,
            signal.envelope,
            signal.sample_rate,
            signal.spectrogram,
            frame_probs,
            frame_rate=signal.frame_rate,
            cfg=cfg,
        )
        base = tree_scores(ftable.values, models.s1_model, feature_names=ftable.names)
        lens_outputs["s1_tree"] = base
    elif frame_probs is not None:
        # Frame-only baseline mode when s1_scorer.npz is absent (e.g. Benchmark #2)
        p_s1 = np.clip(ev_mat[:, 0], 1e-3, 1.0 - 1e-3)
        p_s2 = np.clip(ev_mat[:, 1], 1e-3, 1.0 - 1e-3)
        base = logit(p_s1) - 0.5 * np.maximum(0.0, logit(p_s2))
        lens_outputs["frame_direct"] = base
    else:
        raise RuntimeError("LearnedDetector requires at least frame_model.npz or s1_scorer.npz")

    total = base.copy()

    if cfg.use_frame_evidence and cfg.frame_evidence_weight != 0.0 and frame_probs is not None and models.s1_model is not None:
        p_s1 = np.clip(ev_mat[:, 0], 1e-3, 1.0 - 1e-3)
        f_term = cfg.frame_evidence_weight * np.clip(logit(p_s1), -cfg.frame_evidence_clip, cfg.frame_evidence_clip)
        lens_outputs["frame_log_odds"] = f_term
        total = total + f_term

    if cfg.use_recording_fingerprint and cfg.recording_fingerprint_weight != 0.0 and frame_probs is not None:
        fp_term = cfg.recording_fingerprint_weight * recording_fingerprint_scores(
            times, signal.spectrogram, frame_probs, frame_rate=signal.frame_rate, cfg=cfg,
        )
        lens_outputs["spectral_fingerprint"] = fp_term
        total = total + fp_term

    if cfg.use_directional_rhythm and cfg.directional_rhythm_weight != 0.0 and frame_probs is not None:
        sym_s1, dir_s1, dir_s2 = directional_rhythm_evidence(times, frame_probs, signal.frame_rate)
        r_term = cfg.directional_rhythm_weight * (dir_s1 - dir_s2 + sym_s1)
        lens_outputs["directional_rhythm"] = r_term
        total = total + r_term

    return total, lens_outputs
