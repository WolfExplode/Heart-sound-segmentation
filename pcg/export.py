"""Non-GUI export formatting and BPM series extraction shared by the CLI and workspace."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from pcg import analysis, annotation as an
from pcg.clock import clock_text
from pcg.engine import AudioSignal, EngineConfig
from pcg.engine.beat_timing import refine_beat_times
from pcg.engine.metrics import calculate_hrv, reported_bpm, usable_intervals
from pcg.present.traces import BPM, RR_ALL, RR_USED, UNCERTAIN_BPM

BPM_SUMMARY_KEYS = ("avg_bpm", "min_bpm", "max_bpm")  # the rest of an Analysis "hrv" summary is HRV proper


def annotation_bpm_curve(spans: an.Spans, params: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed Annotation BPM, with a NaN inside each long gap so a chart does not draw across it."""
    t, _, smooth = annotation_bpm_series(spans, params)
    gaps = np.flatnonzero(np.diff(t) > EngineConfig.from_dict(params).metrics.bpm_max_gap_sec)
    return np.insert(t, gaps + 1, 0.5 * (t[gaps] + t[gaps + 1])), np.insert(smooth, gaps + 1, np.nan)


def annotation_bpm_series(spans: an.Spans, params: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, instant = an.bpm_series(spans)
    cfg = EngineConfig.from_dict(params)
    window = cfg.metrics.output_smoothing_window_sec
    return t, instant, an.smooth_series(t, instant, max(0.05, window / 3.0))


def _annotation_beats(
    spans: an.Spans, signal: Optional[AudioSignal],
) -> Tuple[np.ndarray, np.ndarray]:
    """S1 times of an Annotation, timed like the engine's when *signal* is given, and which intervals are labelled
    throughout (none crosses a noisy or no-heartbeat region)."""
    times = np.array(sorted(s.center for s in spans if s.kind == an.S1), dtype=np.float64)
    if signal is not None:
        times = refine_beat_times(signal.samples, signal.sample_rate, times)
    trusted = np.ones(max(0, len(times) - 1), dtype=bool)
    for region in (s for s in spans if s.kind in an.REGIONS):
        trusted &= ~((times[:-1] < region.end) & (times[1:] > region.start))
    return times, trusted


def annotation_hrv(
    spans: an.Spans, signal: Optional[AudioSignal] = None, params: Optional[dict] = None,
) -> Dict[str, float]:
    """HRV summary from the labelled S1 sounds, with the same keys as an Analysis has."""
    times, trusted = _annotation_beats(spans, signal)
    summary = calculate_hrv(times, EngineConfig.from_dict(params).metrics, trusted)[2]
    return {k: float(v) for k, v in summary.items() if np.isfinite(v)}


def resolve_rr_series(
    a: analysis.Analysis,
    *,
    source: str = "analysis",
    annotation_spans: Optional[an.Spans] = None,
    signal: Optional[AudioSignal] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time at the end of each S1-S1 interval, the interval in seconds, and whether HRV counts it."""
    if source == "annotation":
        if annotation_spans is None:
            raise ValueError("Annotation source requested, but no annotation spans were provided.")
        times, trusted = _annotation_beats(annotation_spans, signal)
        used = usable_intervals(times, EngineConfig.from_dict(a.params).metrics, trusted)
        return times[1:], np.diff(times), used
    every, counted = a.trace(RR_ALL), a.trace(RR_USED)
    if every is None:
        raise ValueError("This Analysis has no beat intervals. Analyze the recording again.")
    t = np.asarray(every.times(), dtype=np.float64)
    used = np.zeros(len(t), dtype=bool) if counted is None else np.isin(t, np.asarray(counted.times()))
    return t, np.asarray(every.y, dtype=np.float64), used


def resolve_bpm_series(
    a: analysis.Analysis,
    *,
    source: str = "analysis",
    annotation_spans: Optional[an.Spans] = None,
    smoothed: bool = False,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if source == "annotation":
        if annotation_spans is None:
            raise ValueError("Annotation source requested, but no annotation spans were provided.")
        if smoothed:
            t, bpm = annotation_bpm_curve(annotation_spans, a.params)
        else:
            t, bpm = an.bpm_series(annotation_spans)
        return np.asarray(t, dtype=np.float64), np.asarray(bpm, dtype=np.float64), "bpm_annotation"
    tr = a.trace(BPM)
    if tr is None:
        raise ValueError("This Analysis has no BPM trace.")
    if smoothed:  # for charts, which draw the uncertain part themselves
        return np.asarray(tr.times(), dtype=np.float64), np.asarray(tr.y, dtype=np.float64), "bpm"
    return (*reported_bpm_series(a), "bpm")


def reported_bpm_series(a: analysis.Analysis) -> Tuple[np.ndarray, np.ndarray]:
    """The Analysis BPM curve that figures and exports use; see ``reported_bpm``."""
    tr, uncertain = a.trace(BPM), uncertain_bpm_series(a)
    if tr is None:
        return np.empty(0), np.empty(0)
    y = np.asarray(tr.y, dtype=np.float64)
    return np.asarray(tr.times(), dtype=np.float64), reported_bpm(y, None if uncertain is None else uncertain[1])


def uncertain_bpm_series(a: analysis.Analysis) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The Analysis BPM curve where the detector doubts its beats (NaN elsewhere), or None if it never does."""
    tr = a.trace(UNCERTAIN_BPM)
    return None if tr is None else (np.asarray(tr.times(), dtype=np.float64), np.asarray(tr.y, dtype=np.float64))


def write_bpm_csv(
    path: Path,
    times,
    bpm,
    header: str,
    time_format: str = "seconds",
    *,
    t_range: Optional[Tuple[float, float]] = None,
) -> None:
    t_arr = np.asarray(times, dtype=np.float64)
    b_arr = np.asarray(bpm, dtype=np.float64)
    if t_range is not None:
        t0, t1 = t_range
        keep = (t_arr >= t0) & (t_arr <= t1)
        t_arr, b_arr = t_arr[keep], b_arr[keep]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_time_columns(time_format) + [header])
        for t, b in zip(t_arr, b_arr):
            if b == b:
                w.writerow(_stamps(t, time_format) + [f"{b:.3f}"])


def _time_columns(time_format: str) -> list:
    return {"seconds": ["time_sec"], "clock": ["time"], "both": ["time_sec", "time"]}[time_format]


def _stamps(t: float, time_format: str) -> list:
    if time_format == "seconds":
        return [f"{t:.3f}"]
    return [clock_text(t)] if time_format == "clock" else [f"{t:.3f}", clock_text(t)]


def write_rr_csv(
    path: Path,
    times,
    rr_sec,
    used,
    time_format: str = "seconds",
    *,
    t_range: Optional[Tuple[float, float]] = None,
) -> None:
    """One row per interval, including those HRV leaves out, so another tool can apply its own rules."""
    t0, t1 = t_range if t_range is not None else (-np.inf, np.inf)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_time_columns(time_format) + ["rr_ms", "used_for_hrv"])
        for t, rr, ok in zip(times, rr_sec, used):
            if t0 <= t <= t1:
                w.writerow(_stamps(t, time_format) + [f"{1000.0 * rr:.1f}", int(ok)])


def summary_text(a: analysis.Analysis, annotation_hrv: Optional[Dict[str, float]] = None) -> str:
    """Plain-text summary. With *annotation_hrv*, the HRV figures are those from the Annotation."""
    s = a.summary
    bpm = s.get("bpm") or {}
    lines = [
        f"Recording: {a.recording_name}",
        f"Fingerprint: {a.fingerprint} ({a.channel})",
        f"Algorithm: {a.algorithm_used}" + (f" — {a.algorithm_switch_reason}" if a.algorithm_switch_reason else ""),
        f"Duration: {a.duration_sec:.1f} s",
    ]
    if bpm:
        lines.append(f"BPM: start {bpm['start_bpm']:.1f}, range {bpm['min_bpm']:.1f}–{bpm['max_bpm']:.1f}")
    hrv = s.get("hrv") or {}
    if annotation_hrv is not None:
        hrv = {k: v for k, v in hrv.items() if k in BPM_SUMMARY_KEYS}
    lines += [f"{k}: {v:.4g}" for k, v in hrv.items()]
    if annotation_hrv is not None:
        lines.append("HRV from the Annotation:")
        lines += [f"{k}: {v:.4g}" for k, v in annotation_hrv.items()]
    gate = s.get("gate") or {}
    lines.append(
        "Plausibility gate: "
        + ("FAILED — " + "; ".join(gate.get("reasons") or []) if gate.get("failed") else "passed")
    )
    lines.append(f"Defects: {len(a.defects)}")
    return "\n".join(lines) + "\n"
