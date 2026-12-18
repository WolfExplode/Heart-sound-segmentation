"""Envelope transient edge detection and cycle sound boundary geometry."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def find_transient_bounds(
    peak_idx: int,
    half_window: int,
    min_half: int,
    max_half: int,
    n_samples: int,
    envelope: np.ndarray,
    edge_alpha: float,
    edge_n_exp: float,
) -> Tuple[int, int]:
    """Walk outward through a super-Gaussian-weighted envelope to find ``[start, end)``."""
    try:
        left = max(0, peak_idx - half_window)
        right = min(n_samples - 1, peak_idx + half_window)
        n_win = right - left + 1
        sigma = max(1.0, n_win / 4.0)
        dist = np.abs(np.arange(left, right + 1, dtype=np.float64) - peak_idx)
        weighted = np.exp(-((dist / sigma) ** edge_n_exp)) * envelope[left : right + 1]
        center_offset = peak_idx - left
        peak_val = float(weighted[center_offset])
        if peak_val <= 0.0:
            raise ValueError("zero peak")
        thresh = edge_alpha * peak_val

        start = left
        for k in range(center_offset - 1, -1, -1):
            if weighted[k] <= thresh:
                start = left + k + 1
                break

        end = right
        for k in range(center_offset + 1, len(weighted)):
            if weighted[k] <= thresh:
                end = left + k - 1
                break

        start = max(0, min(max(start, peak_idx - max_half), peak_idx - min_half))
        end = min(n_samples - 1, max(min(end, peak_idx + max_half), peak_idx + min_half))
        return int(start), int(end + 1)
    except Exception:
        return max(0, peak_idx - half_window), min(n_samples, peak_idx + half_window + 1)


def resolve_boundary_overlap(
    s1_start: int, s1_end: int, s2_start: int, s2_end: int, s1_next: int,
) -> Tuple[int, int, int, int]:
    """Resolve S1/S2 window overlaps and clip S2 end to the next cycle start."""
    if s2_start < s1_end:
        mid = (s1_end + s2_start) // 2
        s1_end = max(s1_start + 1, min(s1_end, mid))
        s2_start = max(s2_start, s1_end)
    if s2_end >= s1_next:
        s2_end = min(s2_end, s1_next)
    return s1_start, s1_end, s2_start, s2_end


def paint_cycle_boundaries(
    s1: int,
    s2: int,
    s1_next: int,
    sound_half: int,
    n_samples: int,
    *,
    envelope: Optional[np.ndarray] = None,
    edge_alpha: float = 0.03,
    edge_n_exp: float = 4.0,
    min_half: int = 1,
    max_half: int = 50,
    use_transient_detection: bool = True,
) -> Tuple[int, int, int, int]:
    """Compute ``(s1_start, s1_end, s2_start, s2_end)`` for one cardiac cycle."""
    if use_transient_detection and envelope is not None:
        s1_start, s1_end = find_transient_bounds(
            s1, sound_half, min_half, max_half, n_samples, envelope, edge_alpha, edge_n_exp,
        )
        s2_start, s2_end = find_transient_bounds(
            s2, sound_half, min_half, max_half, n_samples, envelope, edge_alpha, edge_n_exp,
        )
    else:
        s1_start = max(0, s1 - sound_half)
        s1_end = min(n_samples, s1 + sound_half + 1)
        s2_start = max(0, s2 - sound_half)
        s2_end = min(n_samples, s2 + sound_half + 1)

    return resolve_boundary_overlap(s1_start, s1_end, s2_start, s2_end, s1_next)
