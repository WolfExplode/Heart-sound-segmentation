"""Display-only large-gap and quiet-window overlays for analyzed runs.

Owns its own ``GapOverlayConfig`` outside ``pcg/engine/config.py`` so presentation-only
settings never pollute the engine's configuration surface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import find_peaks, peak_prominences

from pcg.engine.config import ProposalConfig, TimelineConfig
from pcg.engine.math_utils import interp_linear, phase_durations
from pcg.engine.physiology import cardiac_intervals
from pcg.engine.pipeline import EngineResult
from pcg.engine.types import PhaseCurves, StateSpan

from .explain import _fmt


@dataclass(frozen=True)
class GapOverlayConfig:
    """Presentation-only settings for large-gap and quiet-window overlays."""

    enabled: bool = True
    prominence_quantile_insensitive: float = 0.75
    prominence_quantile_sensitive: float = 0.50
    height_scale: float = 0.85
    min_prom_to_noise_floor: float = 6.0


@dataclass(frozen=True)
class LargeGapWindow:
    start_sample: int
    end_sample: int
    source_seg_start: int
    source_seg_end: int
    segment_name: str
    segment_duration_sec: float
    gap_region_duration_sec: float
    bpm_at_mid: float
    cyc0_samples: int
    n_sensitive_peaks: int
    sensitive_peaks_samples: Tuple[int, ...]
    first_sensitive_peak_sample: int
    s1_right: Optional[int] = None

    def hover_text(self) -> str:
        return "\n".join([
            f"segment_name: {self.segment_name}",
            f"bpm_at_mid: {_fmt(self.bpm_at_mid)}",
            f"cyc0_samples: {self.cyc0_samples}",
            f"segment_duration_sec: {_fmt(self.segment_duration_sec)}",
            f"gap_region_duration_sec: {_fmt(self.gap_region_duration_sec)}",
            f"n_sensitive_peaks: {self.n_sensitive_peaks}",
        ])


@dataclass(frozen=True)
class QuietWindow:
    start_sample: int
    end_sample: int
    candidate_state: str
    trigger: str
    first_sensitive_peak_sample: Optional[int] = None
    s1_expected_samples: Optional[int] = None
    pre_pad_samples: Optional[int] = None
    n_sensitive_peaks: Optional[int] = None

    def hover_text(self) -> str:
        lines = [f"candidate_state: {self.candidate_state}", f"trigger: {self.trigger}"]
        if self.n_sensitive_peaks is not None:
            lines.append(f"n_sensitive_peaks: {self.n_sensitive_peaks}")
        return "\n".join(lines)


@dataclass(frozen=True)
class GapDiagnostics:
    large_gap_windows: Tuple[LargeGapWindow, ...]
    quiet_windows: Tuple[QuietWindow, ...]
    decision_peaks_sensitive: np.ndarray
    recovered_peaks_insensitive: np.ndarray
    recovered_peaks_sensitive: np.ndarray


def detect_sensitive_peaks_in_large_gap_windows(
    envelope: np.ndarray,
    sample_rate: int,
    windows: Sequence[Union[LargeGapWindow, Tuple[int, int]]],
    *,
    prominence_quantile: float = 0.50,
    height_scale: float = 0.85,
    min_peak_distance_sec: float = 0.10,
    noise_floor: Optional[np.ndarray] = None,
) -> np.ndarray:
    if sample_rate <= 0 or len(envelope) == 0 or not windows:
        return np.empty(0, dtype=np.int64)
    env = np.asarray(envelope, dtype=np.float64)
    n = len(env)
    min_dist = max(1, int(min_peak_distance_sec * sample_rate))
    q = float(np.clip(prominence_quantile, 0.0, 1.0))
    hs = float(np.clip(height_scale, 0.0, 1.0))
    nf = np.asarray(noise_floor, dtype=np.float64) if (noise_floor is not None and len(noise_floor) == n) else None

    out: List[int] = []
    for w in windows:
        lo, hi = (w.start_sample, w.end_sample) if isinstance(w, LargeGapWindow) else (int(w[0]), int(w[1]))
        lo, hi = max(0, min(lo, n)), max(0, min(hi, n))
        if hi <= lo + 3:
            continue
        seg = env[lo:hi]
        prom = max(0.0, float(np.quantile(seg, q)))
        height = (nf[lo:hi] * hs) if nf is not None else None
        pk, _ = find_peaks(seg, height=height, prominence=prom, distance=min_dist)
        if len(pk):
            out.extend((lo + pk).tolist())
    return np.asarray(sorted(set(int(x) for x in out if 0 <= x < n)), dtype=np.int64)


def find_gap_windows(
    spans: Sequence[StateSpan],
    n_samples: int,
    bpm_prior_raster: Tuple[np.ndarray, np.ndarray],
    fallback_bpm: float,
    sample_rate: int,
    envelope: np.ndarray,
    *,
    phase_curves: Optional[PhaseCurves] = None,
    noise_floor: Optional[np.ndarray] = None,
    gap_cfg: GapOverlayConfig = GapOverlayConfig(),
    timeline_cfg: TimelineConfig = TimelineConfig(),
    proposal_cfg: ProposalConfig = ProposalConfig(),
) -> Tuple[List[LargeGapWindow], List[QuietWindow]]:
    if n_samples <= 0 or sample_rate <= 0:
        return [], []
    t_r, bpm_r = bpm_prior_raster
    if len(t_r) < 2 or len(t_r) != len(bpm_r):
        return [], []

    sr = float(sample_rate)
    env_arr = np.asarray(envelope, dtype=np.float64)
    nf_arr = np.asarray(noise_floor, dtype=np.float64) if (noise_floor is not None and len(noise_floor) == len(env_arr)) else None
    sys_t = phase_curves.systole_times if phase_curves is not None else None
    sys_d = phase_curves.systole if phase_curves is not None else None
    dia_t = phase_curves.diastole_times if phase_curves is not None else None
    dia_d = phase_curves.diastole if phase_curves is not None else None

    def _clears_floor(peaks: np.ndarray) -> bool:
        if gap_cfg.min_prom_to_noise_floor <= 0 or nf_arr is None or len(peaks) == 0:
            return True
        proms = peak_prominences(env_arr, peaks)[0]
        floors = nf_arr[peaks]
        ok = floors > 0
        return True if not np.any(ok) else bool(np.nanmedian(proms[ok] / floors[ok]) >= gap_cfg.min_prom_to_noise_floor)

    windows: List[LargeGapWindow] = []
    quiet: List[QuietWindow] = []
    for sp in spans:
        a0, a1 = max(0, min(sp.start, n_samples)), max(0, min(sp.end, n_samples))
        if a1 <= a0 or sp.state not in ("S1", "systole", "S2", "diastole"):
            continue
        width = a1 - a0
        t_mid = 0.5 * (a0 + a1) / sr
        bpm_val = interp_linear(t_mid, t_r, bpm_r)
        bpm = float(bpm_val) if (bpm_val is not None and bpm_val > 0) else float(fallback_bpm)
        ivs = cardiac_intervals(bpm, timeline_cfg)
        durs = phase_durations(t_mid, bpm, ivs, sys_t, sys_d, dia_t, dia_d)
        cyc0 = sum(max(1, round(sec * sr)) for sec in durs)
        if width < max(4, int(round((1.0 - timeline_cfg.rebuild_max_scale_deviation) * max(1, cyc0)))):
            continue

        pk_sens = detect_sensitive_peaks_in_large_gap_windows(
            env_arr, sample_rate, [(a0, a1)],
            prominence_quantile=gap_cfg.prominence_quantile_sensitive,
            height_scale=gap_cfg.height_scale,
            min_peak_distance_sec=proposal_cfg.min_peak_distance_sec,
            noise_floor=nf_arr,
        )
        if len(pk_sens) == 0:
            quiet.append(QuietWindow(a0, a1, sp.state, "quiet_entire_gap_region"))
            continue

        first_pk = int(np.min(pk_sens))
        s1_exp = max(1, int(round(ivs.s1_nominal * sr)))
        pre_pad = max(0, s1_exp // 2)
        new_lo = max(a0, min(first_pk - pre_pad, a1))
        if new_lo > a0:
            quiet.append(QuietWindow(a0, new_lo, sp.state, "trim_quiet_prefix", first_pk, s1_exp, pre_pad))
        if a1 - new_lo < max(4, int(round(ivs.min_feasible_cycle * sr))):
            continue

        in_reg = pk_sens[(pk_sens >= new_lo) & (pk_sens < a1)]
        if not _clears_floor(in_reg):
            quiet.append(QuietWindow(new_lo, a1, sp.state, "noise_below_floor", n_sensitive_peaks=int(in_reg.size)))
            continue

        windows.append(LargeGapWindow(
            start_sample=new_lo,
            end_sample=a1,
            source_seg_start=a0,
            source_seg_end=a1,
            segment_name=sp.state,
            segment_duration_sec=width / sr,
            gap_region_duration_sec=(a1 - new_lo) / sr,
            bpm_at_mid=bpm,
            cyc0_samples=cyc0,
            n_sensitive_peaks=int(in_reg.size),
            sensitive_peaks_samples=tuple(int(x) for x in in_reg.tolist()),
            first_sensitive_peak_sample=first_pk,
            s1_right=sp.s1_next,
        ))
    return windows, quiet


def compute_gap_diagnostics(
    result: EngineResult,
    *,
    gap_cfg: GapOverlayConfig = GapOverlayConfig(),
    timeline_cfg: TimelineConfig = TimelineConfig(),
    proposal_cfg: ProposalConfig = ProposalConfig(),
) -> Optional[GapDiagnostics]:
    tl_res = result.timeline_result
    if tl_res is None or not gap_cfg.enabled:
        return None
    env = result.signal.envelope
    sr = result.sample_rate
    nf = result.signal.noise_floor
    windows, quiet = find_gap_windows(
        tl_res.timeline.real_spans(),
        len(env),
        (tl_res.bpm_prior_times, tl_res.bpm_prior),
        tl_res.fallback_bpm,
        sr,
        env,
        phase_curves=tl_res.phase_curves_final,
        noise_floor=nf,
        gap_cfg=gap_cfg,
        timeline_cfg=timeline_cfg,
        proposal_cfg=proposal_cfg,
    )
    decision_peaks = np.asarray(sorted({pk for w in windows for pk in w.sensitive_peaks_samples}), dtype=np.int64)
    rec: Dict[str, np.ndarray] = {}
    for mode, q in (
        ("insensitive", gap_cfg.prominence_quantile_insensitive),
        ("sensitive", gap_cfg.prominence_quantile_sensitive),
    ):
        rec[mode] = (
            detect_sensitive_peaks_in_large_gap_windows(
                env, sr, windows, prominence_quantile=q, height_scale=gap_cfg.height_scale,
                min_peak_distance_sec=proposal_cfg.min_peak_distance_sec, noise_floor=nf,
            )
            if windows
            else np.empty(0, dtype=np.int64)
        )
    return GapDiagnostics(
        large_gap_windows=tuple(windows),
        quiet_windows=tuple(quiet),
        decision_peaks_sensitive=decision_peaks,
        recovered_peaks_insensitive=rec["insensitive"],
        recovered_peaks_sensitive=rec["sensitive"],
    )
