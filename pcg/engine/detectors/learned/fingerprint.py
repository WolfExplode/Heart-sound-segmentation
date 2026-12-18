"""Recording-level Spectral fingerprint adaptation lens.

Learns per-recording median S1 and S2 spectral templates from high-confidence
FrameNet detections and projects every candidate onto their S1 - S2 contrast axis.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ...config import DecoderConfig


def recording_fingerprint_scores(
    times: np.ndarray,
    spectrogram: np.ndarray,
    frame_probs: np.ndarray,
    *,
    frame_rate: int = 100,
    cfg: DecoderConfig = DecoderConfig(),
) -> np.ndarray:
    """Project each candidate's local spectrum onto the recording's S1 vs S2 template axis."""
    if len(times) == 0 or len(spectrogram) == 0 or len(frame_probs) == 0:
        return np.zeros(len(times), dtype=np.float64)
    first = find_peaks(frame_probs[:, 1], height=cfg.recording_template_s1_min_prob, distance=20)[0]
    second = find_peaks(frame_probs[:, 2], height=cfg.recording_template_s2_min_prob, distance=20)[0]
    if min(len(first), len(second)) < int(cfg.recording_template_min_peaks):
        return np.zeros(len(times), dtype=np.float64)

    frames = np.clip(np.rint(times * frame_rate).astype(int), 0, len(spectrogram) - 1)

    def _local_spectra(indices: np.ndarray) -> np.ndarray:
        nearby = np.clip(indices[:, None] + np.arange(-2, 3), 0, len(spectrogram) - 1)
        return spectrogram[nearby].mean(axis=1)

    s1_tmpl = np.median(_local_spectra(first), axis=0)
    s2_tmpl = np.median(_local_spectra(second), axis=0)
    contrast = s1_tmpl - s2_tmpl
    proj = (_local_spectra(frames) - 0.5 * (s1_tmpl + s2_tmpl)) @ contrast
    clip = float(cfg.recording_template_evidence_clip)
    return np.clip(2.0 * proj / (float(contrast @ contrast) + float(cfg.recording_template_ridge)), -clip, clip)
