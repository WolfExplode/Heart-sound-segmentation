"""S2 placement inside decoded S1 -> S1 cycles (learned cycle delay regressor + frame P(S2) picker)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ...config import DecoderConfig
from ...models import tree_scores
from ...types import ConditionedSignal, ProposalSet
from .features import build_s2_cycle_features, frame_peak_features


def _frame_s2_center(prob: np.ndarray, min_prob: float) -> Optional[float]:
    """Center of mass (in frames) of the run above *min_prob* that holds the highest P(S2)."""
    if not len(prob) or float(prob.max()) < min_prob:
        return None
    left = right = int(prob.argmax())
    while left > 0 and prob[left - 1] >= min_prob:
        left -= 1
    while right < len(prob) - 1 and prob[right + 1] >= min_prob:
        right += 1
    run = prob[left : right + 1]
    return left + float((np.arange(len(run)) * run).sum() / run.sum())


def place_s2_in_cycles(
    s1_peaks: np.ndarray,
    signal: ConditionedSignal,
    proposals: ProposalSet,
    cfg: DecoderConfig,
    s2_model: Optional[Dict[str, np.ndarray]] = None,
) -> List[Tuple[int, int]]:
    """Pair each complete S1 -> S1 cycle with its audible S2 (cycles without one stay unpaired).

    - When ``s2_model`` is available: predict S1 -> S2 delay from cycle duration, FrameNet
      S2 probability trace (raw + 9-cycle median), and normalized cycle envelope. A confident
      FrameNet S2 overrides that delay, because the regressor learned mostly from children and
      places the later S2 of adults too early. The regressor always returns a delay, and
      FrameNet infers S2 from rhythm even in silence, so the envelope must also rise above the
      noise floor within 50 ms of the predicted time.
    - Otherwise: select the highest-P(S2) proposal inside the physiological S2 window.
    """
    n_s1 = len(s1_peaks)
    if n_s1 < 2:
        return []
    sr = signal.sample_rate
    frame_probs = proposals.frame_probs

    if s2_model is not None and frame_probs is not None and len(frame_probs) > 0:
        ftable = build_s2_cycle_features(
            s1_peaks, signal.envelope, sr, frame_probs, frame_rate=signal.frame_rate,
        )
        delays_sec = tree_scores(ftable.values, s2_model, feature_names=ftable.names)
        min_off = max(1, int(round(cfg.s2_search_min_sec * sr)))
        max_off = max(min_off + 1, int(round(cfg.s2_search_max_sec * sr)))
        reach_f, reach_s = int(round(0.05 * signal.frame_rate)), int(round(0.05 * sr))
        samples_per_frame = sr / float(signal.frame_rate)
        pairs: List[Tuple[int, int]] = []
        for i in range(n_s1 - 1):
            a, b = int(s1_peaks[i]), int(s1_peaks[i + 1])
            if b <= a + 2:
                continue
            pred = a + int(round(float(delays_sec[i]) * sr))
            earliest, latest = a + min(min_off, (b - a) // 3), min(b - 1, a + max_off)
            first = int(earliest / samples_per_frame)
            last = int(min(latest, b - cfg.s2_min_before_next_s1_sec * sr) / samples_per_frame)
            seen = _frame_s2_center(frame_probs[first : max(first, last), 2], cfg.s2_frame_trust_prob)
            if seen is not None:
                pred = int(round((first + seen + 0.5) * samples_per_frame))
            pred = max(earliest, min(pred, latest))
            frame = int(round(pred * signal.frame_rate / float(sr)))
            near_prob = frame_probs[max(0, frame - reach_f) : frame + reach_f + 1, 2]
            loudest = float(signal.envelope[max(0, pred - reach_s) : pred + reach_s + 1].max())
            s1_loudest = float(signal.envelope[max(0, a - reach_s) : a + reach_s + 1].max())
            if (
                loudest > cfg.s2_audible_floor_ratio * float(signal.noise_floor[pred])
                and loudest > cfg.s2_audible_s1_ratio * s1_loudest
                and len(near_prob)
                and float(near_prob.max()) >= cfg.s2_audible_min_prob
            ):
                pairs.append((a, pred))
        return pairs

    # FrameNet S2 peak fallback when s2_regressor.npz is not yet trained
    if frame_probs is None or len(frame_probs) == 0:
        return []
    raw = proposals.candidates
    if len(raw) == 0:
        return []
    s2_prob = frame_peak_features(raw / float(sr), frame_probs, signal.frame_rate)[0][:, 1]
    left = raw.searchsorted(s1_peaks + cfg.s2_search_min_sec * sr)
    upper_bound = np.minimum(
        s1_peaks + cfg.s2_search_max_sec * sr,
        np.r_[s1_peaks[1:] - cfg.s2_min_before_next_s1_sec * sr, np.inf],
    )
    right = raw.searchsorted(upper_bound)
    pairs = []
    for start, lo, hi in zip(s1_peaks, left, right):
        if hi > lo:
            best = int(lo + np.argmax(s2_prob[lo:hi]))
            if s2_prob[best] >= cfg.s2_frame_prob_min:
                pairs.append((int(start), int(raw[best])))
    return pairs
