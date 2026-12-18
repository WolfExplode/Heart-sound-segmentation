"""Policy-driven Pass 3 StateTimeline builder and beat-attribution reconciler."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import TimelineConfig
from ..math_utils import bpm_at_time, clean_duration_series, dense_raster
from ..physiology import cardiac_intervals
from ..types import (
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    PeakType,
    PhaseCurves,
    StateSpan,
)
from .bounds import paint_cycle_boundaries
from .model import StateTimeline
from .repair import active_noise_intervals, intersects_any, noise_sample_intervals, repair_hf_noise


@dataclass(frozen=True)
class TimelineResult:
    """Typed outputs of Pass 3 cardiac-state construction and HF-noise repair."""

    timeline: StateTimeline
    s1_peaks: np.ndarray
    reconciled_attributions: Dict[int, BeatAttribution]
    bpm_prior_times: np.ndarray
    bpm_prior: np.ndarray
    fallback_bpm: float
    noise_windows: Tuple[Tuple[int, int], ...]
    spans_before: Tuple[StateSpan, ...]
    phase_curves_before_repair: PhaseCurves
    phase_curves_final: PhaseCurves
    noise_repair_skipped: Optional[str] = None


def _clean_bpm_prior(
    s1_peaks: np.ndarray,
    noise_ivs: Sequence[Tuple[int, int]],
    sample_rate: int,
    n_samples: int,
    cfg: TimelineConfig,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if sample_rate <= 0 or len(s1_peaks) < 2:
        return None
    merged = active_noise_intervals(noise_ivs)
    sr = float(sample_rate)
    t_list: List[float] = []
    bpm_list: List[float] = []
    for a, b in zip(s1_peaks[:-1], s1_peaks[1:]):
        ai, bi = int(a), int(b)
        if bi <= ai or (merged and intersects_any(ai, bi, merged, n_samples)):
            continue
        rr = (bi - ai) / sr
        if rr > 0 and np.isfinite(rr):
            bpm = 60.0 / rr
            if bpm > 0 and np.isfinite(bpm):
                t_list.append(0.5 * (ai + bi) / sr)
                bpm_list.append(bpm)
    if len(t_list) < 2:
        return None
    t = np.asarray(t_list, dtype=np.float64)
    y = np.asarray(bpm_list, dtype=np.float64)
    order = np.argsort(t)
    t2, y2 = clean_duration_series(
        t[order], y[order], None, sample_rate,
        half_window_sec=cfg.phase_outlier_window_sec, mad_k=cfg.phase_outlier_mad_k,
    )
    return (t2, y2) if len(t2) >= 2 else None


def _seed_cycle_s2(
    s1_list: List[int],
    pairs: Sequence[Tuple[int, int]],
    lt_source: Optional[Tuple[np.ndarray, np.ndarray]],
    fallback_bpm: float,
    sample_rate: int,
    cfg: TimelineConfig,
) -> Tuple[List[int], List[bool]]:
    """Return ``(s2_samples, is_observed)`` for every ``(s1_j, s1_{j+1})`` cycle."""
    pair_map = {int(s1): int(s2) for s1, s2 in pairs}
    min_diastole = int(round(cfg.min_diastole_sec * sample_rate))
    s2_events: List[int] = []
    observed: List[bool] = []
    for j in range(len(s1_list) - 1):
        s1, s1_next = s1_list[j], s1_list[j + 1]
        s2_obs = pair_map.get(s1)
        if s2_obs is not None and s1 < s2_obs < s1_next:
            s2_events.append(s2_obs)
            observed.append(True)
        else:
            bpm = bpm_at_time(s1 / float(sample_rate), lt_source, fallback_bpm)
            ivs = cardiac_intervals(bpm, cfg)
            pred = int(round(s1 + ivs.s1_s2_nominal * sample_rate))
            reserve = min(min_diastole, (s1_next - s1) // 2)
            s2_events.append(max(s1 + 1, min(pred, s1_next - reserve)))
            observed.append(False)
    return s2_events, observed


def _build_fixed_snapshot(
    s1_list: List[int], s2_events: List[int], sound_half: int, n_samples: int,
) -> Tuple[StateSpan, ...]:
    out: List[StateSpan] = []
    for i in range(len(s1_list) - 1):
        s1, s1_next = s1_list[i], s1_list[i + 1]
        s2 = max(s1 + 1, min(s2_events[i], s1_next - 1))
        s1_s, s1_e, s2_s, s2_e = paint_cycle_boundaries(
            s1, s2, s1_next, sound_half, n_samples, use_transient_detection=False,
        )
        if s1_e > s1_s:
            out.append(StateSpan(s1_s, s1_e, "S1", s1=s1, s2=s2, s1_next=s1_next))
        if s2_s > s1_e:
            out.append(StateSpan(s1_e, s2_s, "systole", s1=s1, s2=s2, s1_next=s1_next))
        if s2_e > s2_s:
            out.append(StateSpan(s2_s, s2_e, "S2", s1=s1, s2=s2, s1_next=s1_next))
        if s1_next > s2_e:
            out.append(StateSpan(s2_e, s1_next, "diastole", s1=s1, s2=s2, s1_next=s1_next))
    return tuple(out)


def _reconcile_attributions(
    detection: DetectionResult,
    timeline: StateTimeline,
) -> Dict[int, BeatAttribution]:
    """Keep peak verdicts consistent with post-repair StateTimeline spans (eliminating stale swaps)."""
    out: Dict[int, BeatAttribution] = {}
    sound_spans = [s for s in timeline.real_spans() if s.state in ("S1", "S2")]
    starts = [s.start for s in sound_spans]

    # Drop any old S1/S2 attribution that was cleared & overwritten by noise repair with the opposite state.
    import bisect

    def _covering_sound(sample: int) -> Optional[StateSpan]:
        k = bisect.bisect_right(starts, sample)
        if k > 0 and sound_spans[k - 1].start <= sample < sound_spans[k - 1].end:
            return sound_spans[k - 1]
        return None

    for idx, attr in detection.attributions.items():
        sp = _covering_sound(idx)
        if sp is not None and sp.source == "noise_repaired":
            # Superseded by synthetic cycle interpolation; drop stale pre-repair label.
            continue
        if sp is not None and sp.state in ("S1", "S2"):
            kind = PeakType.kind_of(attr.label)
            if kind in ("S1", "S2") and kind != sp.state:
                # Re-align superseded candidate to NOISE so post-repair timeline is canonical truth.
                out[idx] = BeatAttribution(
                    sample=idx,
                    peak_type=PeakType.NOISE,
                    s1_prob=attr.s1_prob,
                    s2_prob=attr.s2_prob,
                    noise_prob=attr.noise_prob,
                    selected_s1=False,
                    source=attr.source,
                    lens_scores=attr.lens_scores,
                )
                continue
        out[idx] = attr

    # Add explicit attributions for any noise-repaired S1/S2 spans.
    for sp in sound_spans:
        if sp.source != "noise_repaired":
            continue
        sample = int(sp.s1) if (sp.state == "S1" and sp.s1 is not None) else (
            int(sp.s2) if (sp.state == "S2" and sp.s2 is not None) else int(round(sp.center))
        )
        out[sample] = BeatAttribution(
            sample=sample,
            peak_type=PeakType.S1_REPAIRED if sp.state == "S1" else PeakType.S2_REPAIRED,
            s1_prob=1.0 if sp.state == "S1" else 0.0,
            s2_prob=1.0 if sp.state == "S2" else 0.0,
            noise_prob=0.0,
            selected_s1=(sp.state == "S1"),
            source="noise_repaired",
        )
    return out


def build_state_timeline(
    signal: ConditionedSignal,
    detection: DetectionResult,
    cfg: TimelineConfig = TimelineConfig(),
) -> Optional[TimelineResult]:
    """Build canonical StateTimeline, apply transient edges and HF-noise repair."""
    n_samples = signal.n_samples
    sr = signal.sample_rate
    if n_samples <= 0 or sr <= 0:
        return None

    s1_list = sorted(dict.fromkeys(int(x) for x in detection.s1_peaks.tolist() if 0 <= int(x) < n_samples))
    if len(s1_list) < 2:
        return None

    peaks_arr = np.asarray(s1_list, dtype=np.int64)
    rr = np.diff(peaks_arr) / float(sr)
    valid_rr = rr[np.isfinite(rr) & (rr > 0)]
    fallback_bpm = float(60.0 / np.median(valid_rr)) if len(valid_rr) else 80.0
    if not np.isfinite(fallback_bpm) or fallback_bpm <= 0:
        fallback_bpm = 80.0

    noise_ivs = noise_sample_intervals(signal.noise_segments, sr, n_samples)
    lt_clean = _clean_bpm_prior(peaks_arr, noise_ivs, sr, n_samples, cfg)
    bpm_prior_t, bpm_prior = dense_raster(
        lt_clean[0] if lt_clean is not None else [],
        lt_clean[1] if lt_clean is not None else [],
        n_samples, sr, fallback_value=fallback_bpm,
    )

    sound_half = max(1, int(round(0.5 * cfg.sound_max_sec * sr)))
    min_half = max(1, int(round(0.5 * cfg.sound_min_sec * sr)))
    max_half = sound_half

    s2_events, s2_observed = _seed_cycle_s2(s1_list, detection.s1_s2_pairs, lt_clean, fallback_bpm, sr, cfg)
    spans_before = _build_fixed_snapshot(s1_list, s2_events, sound_half, n_samples)

    env = signal.envelope
    sr_f = float(sr)
    spans: List[StateSpan] = []
    n_peaks = len(s1_list)

    for i in range(n_peaks):
        s1 = s1_list[i]
        is_last = i + 1 >= n_peaks
        s1_next = s1_list[i + 1] if not is_last else n_samples
        if s1_next <= s1:
            continue

        if i < len(s2_events):
            s2 = s2_events[i]
            s2_src = "measured" if s2_observed[i] else "nominal_s2"
        else:
            ivs_last = cardiac_intervals(bpm_at_time(s1 / sr_f, lt_clean, fallback_bpm), cfg)
            s2 = int(round(s1 + ivs_last.s1_s2_nominal * sr_f))
            s2_src = "nominal_s2"
        s2 = max(s1 + 1, min(s2, s1_next - 1))

        s1_s, s1_e, s2_s, s2_e = paint_cycle_boundaries(
            s1, s2, s1_next, sound_half, n_samples,
            envelope=env, edge_alpha=cfg.edge_alpha, edge_n_exp=cfg.edge_super_gaussian_n,
            min_half=min_half, max_half=max_half, use_transient_detection=True,
        )

        if cfg.clamp_midpoints:
            if i > 0:
                s1_s = max(s1_s, (s2_events[i - 1] + s1) // 2 + 1)
            mid = (s1 + s2) // 2
            s1_e = min(s1_e, max(s1 + 1, mid))
            s2_s = max(s2_s, min(s2, mid + 1))
            if not is_last:
                s2_e = min(s2_e, max(s2 + 1, (s2 + s1_next) // 2))

        if is_last:
            ivs_r = cardiac_intervals(bpm_at_time(s1 / sr_f, lt_clean, fallback_bpm), cfg)
            dia_end = min(n_samples, s2_e + int(round(1.5 * ivs_r.s2_s1_nominal * sr_f)))
        else:
            dia_end = s1_next

        if s1_e > s1_s:
            spans.append(StateSpan(s1_s, s1_e, "S1", s1=s1, s2=s2, s1_next=dia_end, source="measured"))
        if s2_s > s1_e:
            spans.append(StateSpan(s1_e, s2_s, "systole", s1=s1, s2=s2, s1_next=dia_end, source="measured"))
        if s2_e > s2_s:
            spans.append(StateSpan(s2_s, s2_e, "S2", s1=s1, s2=s2, s1_next=dia_end, source=s2_src))
        if dia_end > s2_e:
            spans.append(StateSpan(s2_e, dia_end, "diastole", s1=s1, s2=s2, s1_next=dia_end, source="measured"))

    timeline = StateTimeline(n_samples, sr, spans).sequential()
    curves_before = timeline.measured_phase_curves(noise_ivs, cfg)
    repaired, skipped_reason = repair_hf_noise(
        timeline, noise_ivs, (bpm_prior_t, bpm_prior), fallback_bpm, curves_before, cfg,
    )
    curves_final = repaired.measured_phase_curves(noise_ivs, cfg) if repaired is not timeline else curves_before

    final_s1 = repaired.s1_beats()
    if len(final_s1) == 0:
        final_s1 = peaks_arr

    reconciled = _reconcile_attributions(detection, repaired)
    return TimelineResult(
        timeline=repaired,
        s1_peaks=final_s1,
        reconciled_attributions=reconciled,
        bpm_prior_times=bpm_prior_t,
        bpm_prior=bpm_prior,
        fallback_bpm=fallback_bpm,
        noise_windows=tuple(noise_ivs),
        spans_before=spans_before,
        phase_curves_before_repair=curves_before,
        phase_curves_final=curves_final,
        noise_repair_skipped=skipped_reason,
    )
