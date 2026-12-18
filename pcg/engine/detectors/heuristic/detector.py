"""Standalone zero-ML HeuristicDetector (envelope rhythm + alternating S1/S2 timing DP).

Truly quarantined behind the ``BeatDetector`` seam: never called by ``LearnedDetector``,
never required on the production path. Useful as a zero-weight baseline or fallback.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import correlate

from ...config import HeuristicConfig, TimelineConfig
from ...physiology import cardiac_intervals
from ...types import (
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    PeakType,
    ProposalSet,
)


def _estimate_period_sec(envelope: np.ndarray, sample_rate: int, cfg: HeuristicConfig) -> float:
    """Estimate dominant cardiac cycle RR (seconds) via downsampled envelope autocorrelation."""
    ds = max(1, sample_rate // 100)
    x = envelope[::ds].astype(np.float64)
    if len(x) < 100:
        return 60.0 / cfg.default_bpm
    fs = sample_rate / float(ds)
    x = x - np.mean(x)
    if np.std(x) < 1e-12:
        return 60.0 / cfg.default_bpm
    ac = correlate(x, x, mode="full")[len(x) - 1 :]
    lo = max(1, int(round((60.0 / cfg.max_bpm) * fs)))
    hi = min(len(ac), int(round((60.0 / cfg.min_bpm) * fs)) + 1)
    if hi <= lo or ac[0] <= 0:
        return 60.0 / cfg.default_bpm
    best_lag = lo + int(np.argmax(ac[lo:hi]))
    return best_lag / fs


class HeuristicDetector:
    """Envelope-only BeatDetector using Weissler timing + amplitude DP (zero ML weights)."""

    name = "heuristic"

    def __init__(
        self,
        config: HeuristicConfig = HeuristicConfig(),
        timeline_config: TimelineConfig = TimelineConfig(),
    ):
        self.config = config
        self.timeline_config = timeline_config

    def detect(
        self,
        signal: ConditionedSignal,
        proposals: ProposalSet,
        *,
        start_bpm_hint: Optional[float] = None,
    ) -> DetectionResult:
        peaks = proposals.envelope_peaks
        sr = signal.sample_rate
        n = len(peaks)
        if n < 2:
            return DetectionResult(
                detector_name=self.name,
                s1_peaks=peaks.copy(),
                s1_s2_pairs=(),
                attributions={},
                candidates=peaks.copy(),
                frame_probs=proposals.frame_probs,
                learned_phase=False,
            )

        rr_est = (60.0 / float(start_bpm_hint)) if (start_bpm_hint and start_bpm_hint > 0) else _estimate_period_sec(
            signal.envelope, sr, self.config,
        )
        bpm_est = float(np.clip(60.0 / max(rr_est, 0.2), self.config.min_bpm, self.config.max_bpm))
        ivs = cardiac_intervals(bpm_est, self.timeline_config)
        sys_exp = ivs.s1_s2_nominal
        dia_exp = max(0.08, ivs.rr_interval - sys_exp)
        cyc_exp = sys_exp + dia_exp

        times = peaks.astype(np.float64) / float(sr)
        amps = signal.envelope[peaks].astype(np.float64)
        amp_scale = float(np.percentile(amps, 75)) + 1e-9
        rel_amp = np.clip(amps / amp_scale, 0.0, 2.0)

        # Alternating 2-state (0=S1, 1=S2) Viterbi DP over envelope peaks.
        neg = -1e18
        dp = np.full((n, 2), neg, dtype=np.float64)
        back = np.full((n, 2, 2), -1, dtype=np.int64)
        skip_pen = self.config.skip_penalty
        win = 6

        for i in range(n):
            em_s1 = 0.25 * min(rel_amp[i], 1.5)
            em_s2 = 0.10 * min(rel_amp[i], 1.5)
            for s, em in ((0, em_s1), (1, em_s2)):
                best = -skip_pen * i + em
                bj, bsj = -1, -1
                for j in range(max(0, i - win), i):
                    dt = times[i] - times[j]
                    skipped = i - j - 1
                    for sj in (0, 1):
                        if sj == 0 and s == 1:
                            trans = -abs(dt - sys_exp) / max(sys_exp, 0.05) + 0.15 * float(amps[j] >= amps[i] * 0.7)
                        elif sj == 1 and s == 0:
                            trans = -abs(dt - dia_exp) / max(dia_exp, 0.05)
                        elif sj == 0 and s == 0:
                            trans = -(0.6 + abs(dt - cyc_exp) / max(cyc_exp, 0.1))
                        else:
                            trans = -(1.5 + abs(dt - cyc_exp) / max(cyc_exp, 0.1))
                        val = dp[j, sj] + trans - skip_pen * skipped + em
                        if val > best:
                            best = val
                            bj, bsj = j, sj
                dp[i, s] = best
                back[i, s, 0] = bj
                back[i, s, 1] = bsj

        best_val = neg
        ei, es = 0, 0
        for i in range(n):
            for s in (0, 1):
                val = dp[i, s] - skip_pen * (n - 1 - i)
                if val > best_val:
                    best_val = val
                    ei, es = i, s

        chain: List[Tuple[int, int]] = []
        i, s = ei, es
        while i >= 0:
            chain.append((int(i), int(s)))
            pi, ps = int(back[i, s, 0]), int(back[i, s, 1])
            i, s = pi, ps
        chain.reverse()

        s1_indices: List[int] = []
        pairs: List[Tuple[int, int]] = []
        role: Dict[int, PeakType] = {}

        for k, (idx, st) in enumerate(chain):
            pk = int(peaks[idx])
            if st == 0:
                s1_indices.append(pk)
                if k + 1 < len(chain) and chain[k + 1][1] == 1:
                    s2_pk = int(peaks[chain[k + 1][0]])
                    pairs.append((pk, s2_pk))
                    role[pk] = PeakType.S1_PAIRED
                    role[s2_pk] = PeakType.S2_PAIRED
                else:
                    role[pk] = PeakType.LONE_S1

        attributions: Dict[int, BeatAttribution] = {}
        for idx, pk_raw in enumerate(peaks):
            pk = int(pk_raw)
            pt = role.get(pk, PeakType.NOISE)
            is_s1 = pt in (PeakType.S1_PAIRED, PeakType.LONE_S1)
            is_s2 = pt == PeakType.S2_PAIRED
            attributions[pk] = BeatAttribution(
                sample=pk,
                peak_type=pt,
                s1_prob=0.8 if is_s1 else 0.1,
                s2_prob=0.8 if is_s2 else 0.1,
                noise_prob=0.1 if (is_s1 or is_s2) else 0.8,
                selected_s1=is_s1,
                source="measured",
                lens_scores=(("rel_amp", float(rel_amp[idx])), ("bpm_est", bpm_est)),
            )

        return DetectionResult(
            detector_name=self.name,
            s1_peaks=np.asarray(s1_indices, dtype=np.int64),
            s1_s2_pairs=tuple(pairs),
            attributions=attributions,
            candidates=peaks.copy(),
            frame_probs=proposals.frame_probs,
            learned_phase=False,
        )
