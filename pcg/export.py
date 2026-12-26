"""Non-GUI export formatting and BPM series extraction shared by the CLI and workspace."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from pcg import analysis, annotation as an
from pcg.clock import clock_text
from pcg.engine import EngineConfig
from pcg.engine.metrics import reported_bpm
from pcg.present.traces import BPM, UNCERTAIN_BPM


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
    columns = {"seconds": ["time_sec"], "clock": ["time"], "both": ["time_sec", "time"]}[time_format]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns + [header])
        for t, b in zip(t_arr, b_arr):
            if b == b:
                if time_format == "seconds":
                    stamps = [f"{t:.3f}"]
                elif time_format == "clock":
                    stamps = [clock_text(t)]
                else:
                    stamps = [f"{t:.3f}", clock_text(t)]
                w.writerow(stamps + [f"{b:.3f}"])


def summary_text(a: analysis.Analysis) -> str:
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
    for k, v in (s.get("hrv") or {}).items():
        lines.append(f"{k}: {v:.4g}")
    gate = s.get("gate") or {}
    lines.append(
        "Plausibility gate: "
        + ("FAILED — " + "; ".join(gate.get("reasons") or []) if gate.get("failed") else "passed")
    )
    lines.append(f"Defects: {len(a.defects)}")
    return "\n".join(lines) + "\n"
