"""Unified candidate Peak extraction: envelope peaks, CoM centering, and FrameNet injection.

Single home for answering "how do we get the candidate Peaks for a recording?" —
replacing logic previously scattered across candidates.py, heuristic/classifier.py,
models/frame_cnn.py, scoring/scorer.py, and decode/cycle_dp.py.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks

from .config import ProposalConfig
from .types import ConditionedSignal, ProposalSet


def refine_peaks_com(
    peaks: np.ndarray,
    envelope: np.ndarray,
    sample_rate: int,
    cfg: ProposalConfig = ProposalConfig(),
) -> np.ndarray:
    """Shift each peak to its super-Gaussian center of mass and merge close peaks."""
    if len(peaks) == 0:
        return np.asarray(peaks, dtype=np.int64)
    n_samples = len(envelope)
    win_samples = int(cfg.peak_refine_window_ms * sample_rate / 1000.0)
    half = max(1, win_samples // 2)
    max_shift = max(0, int(cfg.peak_refine_max_shift_ms * sample_rate / 1000.0))
    sigma = max(1.0, win_samples / 4.0)
    min_merge = max(1, int(cfg.peak_merge_distance_sec * sample_rate))

    refined: List[Tuple[int, float]] = []
    for p in peaks:
        pi = int(p)
        lo, hi = max(0, pi - half), min(n_samples - 1, pi + half)
        t = np.arange(lo, hi + 1, dtype=np.float64)
        w = np.exp(-((np.abs(t - pi) / sigma) ** cfg.peak_refine_super_gaussian_n))
        w_env = w * envelope[lo : hi + 1]
        mass = float(np.sum(w_env))
        if mass <= 0.0:
            idx = pi
        else:
            com = float(np.sum(t * w_env) / mass)
            idx = max(0, min(n_samples - 1, int(round(np.clip(com, pi - max_shift, pi + max_shift)))))
        refined.append((idx, mass))

    refined.sort(key=lambda item: item[0])
    merged: List[Tuple[int, float]] = []
    for idx, mass in refined:
        if not merged or idx - merged[-1][0] >= min_merge:
            merged.append((idx, mass))
        elif mass > merged[-1][1]:
            merged[-1] = (idx, mass)
    return np.asarray([idx for idx, _ in merged], dtype=np.int64)


def extract_envelope_peaks(
    envelope: np.ndarray,
    sample_rate: int,
    noise_floor: np.ndarray,
    cfg: ProposalConfig = ProposalConfig(),
) -> np.ndarray:
    """Extract centered candidate Peaks above the dynamic noise floor."""
    if len(envelope) == 0 or sample_rate <= 0:
        return np.empty(0, dtype=np.int64)
    prom_thresh = float(np.quantile(envelope, cfg.peak_prominence_quantile))
    min_dist = max(1, int(cfg.min_peak_distance_sec * sample_rate))
    raw, _ = find_peaks(envelope, height=noise_floor, prominence=prom_thresh, distance=min_dist)
    return refine_peaks_com(raw, envelope, sample_rate, cfg)


def frame_s1_peak_frames(frame_probs: np.ndarray, threshold: float) -> np.ndarray:
    """Frame index of the P(S1) maximum in each contiguous run at or above *threshold*."""
    if len(frame_probs) == 0:
        return np.empty(0, dtype=np.int64)
    above = np.append(frame_probs[:, 1] >= threshold, False).astype(np.int8)
    edges = np.diff(np.concatenate(([0], above)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return np.asarray([a + int(np.argmax(frame_probs[a:b, 1])) for a, b in zip(starts, ends)], dtype=np.int64)


def inject_frame_candidates(
    envelope_peaks: np.ndarray,
    envelope: np.ndarray,
    sample_rate: int,
    frame_probs: Optional[np.ndarray],
    frame_rate: int = 100,
    cfg: ProposalConfig = ProposalConfig(),
) -> np.ndarray:
    """Propose FrameNet S1 peaks snapped to local envelope maxima when outside merge radius."""
    if frame_probs is None or len(frame_probs) == 0 or cfg.frame_candidate_threshold >= 1.0:
        return np.empty(0, dtype=np.int64)
    centres = np.rint(frame_s1_peak_frames(frame_probs, cfg.frame_candidate_threshold) * (sample_rate / float(frame_rate))).astype(np.int64)
    reach = max(0, int(round(cfg.frame_candidate_snap_sec * sample_rate)))
    merge_dist = float(cfg.frame_candidate_merge_sec * sample_rate)

    added: List[int] = []
    for c in centres:
        lo, hi = max(0, int(c) - reach), min(len(envelope), int(c) + reach + 1)
        if hi <= lo:
            continue
        snapped = lo + int(np.argmax(envelope[lo:hi]))
        right = int(np.searchsorted(envelope_peaks, snapped))
        near = envelope_peaks[max(0, right - 1) : right + 1]
        if len(near) == 0 or float(np.min(np.abs(near - snapped))) > merge_dist:
            added.append(snapped)
    return np.unique(np.asarray(added, dtype=np.int64))


def peak_trough_heights(
    peaks: np.ndarray,
    envelope: np.ndarray,
    troughs: np.ndarray,
) -> np.ndarray:
    """Vectorized peak height above the higher of its two adjacent sanitized troughs."""
    idx = np.asarray(peaks, dtype=np.intp)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    amp = np.asarray(envelope[idx], dtype=np.float64)
    t = np.asarray(troughs, dtype=np.intp)
    if t.size == 0:
        return np.maximum(0.0, amp)

    ins = np.searchsorted(t, idx)
    has_l, has_r = ins > 0, ins < t.size
    col = np.zeros(idx.size, dtype=np.float64)
    l_amp = np.zeros(idx.size, dtype=np.float64)
    r_amp = np.zeros(idx.size, dtype=np.float64)
    l_amp[has_l] = envelope[t[ins[has_l] - 1]]
    r_amp[has_r] = envelope[t[ins[has_r]]]
    both = has_l & has_r
    col[both] = np.maximum(l_amp[both], r_amp[both])
    col[has_l & ~has_r] = l_amp[has_l & ~has_r]
    col[~has_l & has_r] = r_amp[~has_l & has_r]
    return np.maximum(0.0, amp - col)


def build_proposals(
    signal: ConditionedSignal,
    frame_probs: Optional[np.ndarray] = None,
    cfg: ProposalConfig = ProposalConfig(),
) -> ProposalSet:
    """Build the unified candidate ProposalSet for a conditioned PCG signal."""
    env = signal.envelope
    env_peaks = extract_envelope_peaks(env, signal.sample_rate, signal.noise_floor, cfg)
    injected = inject_frame_candidates(env_peaks, env, signal.sample_rate, frame_probs, signal.frame_rate, cfg)
    candidates = np.union1d(env_peaks, injected).astype(np.int64)
    heights = peak_trough_heights(candidates, env, signal.troughs)
    return ProposalSet(
        candidates=candidates,
        envelope_peaks=env_peaks,
        frame_injected=injected,
        trough_height=heights,
        frame_probs=frame_probs,
    )
