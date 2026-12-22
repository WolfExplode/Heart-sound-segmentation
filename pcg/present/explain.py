"""On-demand human-readable hover explanations formatted from numeric EngineResult records.

Lives strictly outside ``pcg/engine/`` so editing wording never alters engine math or
invalidates saved-Analysis code fingerprints.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pcg.engine.config import TimelineConfig
from pcg.engine.math_utils import bpm_at_time
from pcg.engine.physiology import cardiac_intervals
from pcg.engine.pipeline import EngineResult
from pcg.engine.types import BeatAttribution, StateSpan


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4g}"
    if isinstance(v, np.integer):
        return str(int(v))
    return str(v)


def describe(value: Any, indent: str = "") -> List[str]:
    """Flatten a dict / list / scalar into readable hover lines."""
    if isinstance(value, dict):
        lines: List[str] = []
        for k, v in value.items():
            if isinstance(v, (dict, list, tuple)) and v:
                lines.append(f"{indent}{k}:")
                lines.extend(describe(v, indent + "  "))
            else:
                lines.append(f"{indent}{k}: {_fmt(v)}")
        return lines
    if isinstance(value, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in value):
            return [indent + ", ".join(_fmt(v) for v in value)]
        out: List[str] = []
        for v in value:
            out.extend(describe(v, indent + "- "))
        return out
    return [indent + _fmt(value)]


def format_beat_reasoning(attr: Optional[BeatAttribution]) -> List[str]:
    """Format structured numeric ``BeatAttribution`` scores into readable tooltip lines."""
    if attr is None:
        return []
    lines = [
        f"- Verdict: {attr.label}",
        f"- Scores: S1 {attr.s1_prob:.1%}, S2 {attr.s2_prob:.1%}, noise {attr.noise_prob:.1%}",
    ]
    return lines


def _mmssmmm(sample_idx: int, sample_rate: float) -> str:
    t = float(sample_idx) / float(max(sample_rate, 1e-9))
    m = int(t // 60)
    return f"{m}:{t - 60.0 * m:06.3f}"


def bpm_over_time(result: EngineResult) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], float]:
    """The BPM curve without its blank stretches, and the recording's median BPM where there is no curve."""
    rr = np.diff(result.s1_peaks) / float(result.sample_rate)
    median_bpm = 60.0 / float(np.median(rr)) if len(rr) else 80.0
    m = result.metrics
    if m is None:
        return None, median_bpm
    known = np.isfinite(m.smoothed_bpm)
    return (m.bpm_times[known], m.smoothed_bpm[known]), median_bpm


def explain_span(span: StateSpan, *, sample_rate: int, bpm: float, cfg: TimelineConfig = TimelineConfig()) -> List[str]:
    """Build hover tooltip lines for one ``StateSpan``."""
    sr = float(sample_rate)
    ivs = cardiac_intervals(bpm, cfg)
    expected_sec = {
        "S1": ivs.s1_nominal,
        "systole": ivs.s1_s2_nominal,
        "S2": ivs.s2_nominal,
    }.get(span.state, ivs.s2_s1_nominal)

    out: Dict[str, Any] = {
        "expected_ms": int(round(expected_sec * 1000.0)),
        "measured_ms": int(round(span.width / sr * 1000.0)),
    }
    if span.state == "S2":
        at = _mmssmmm(int(span.center), sr)
        out["notes"] = [
            f"No audible S2: placed at {at} from the rhythm." if span.source == "nominal_s2"
            else f"S2 placed at {at} by detector."
        ]
    return describe(out)


def explain_timeline(result: EngineResult, cfg: TimelineConfig = TimelineConfig()) -> List[List[str]]:
    """Return one hover-tooltip line list per ``StateSpan`` in ``result.timeline``."""
    if result.timeline is None:
        return []
    sr = result.sample_rate
    curve, median_bpm = bpm_over_time(result)
    return [
        explain_span(sp, sample_rate=sr, bpm=bpm_at_time(sp.center / sr, curve, median_bpm), cfg=cfg)
        for sp in result.timeline.spans
    ]
