"""On-demand human-readable hover explanations formatted from numeric EngineResult records.

Lives strictly outside ``pcg/engine/`` so editing wording never alters engine math or
invalidates saved-Analysis code fingerprints. Reuses ``spans_before`` directly rather
than recomputing fixed boundaries.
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
    """Format structured numeric ``BeatAttribution`` lens scores into readable tooltip lines."""
    if attr is None:
        return []
    lines = [
        f"- Verdict: {attr.label} (source: {attr.source})",
        f"- Scores: S1 {attr.s1_prob:.1%}, S2 {attr.s2_prob:.1%}, noise {attr.noise_prob:.1%}",
    ]
    if attr.lens_scores:
        lines.append("- Scoring lenses:")
        for name, val in attr.lens_scores:
            lines.append(f"    - {name}: {val:+.3f}")
    return lines


def _mmssmmm(sample_idx: int, sample_rate: float) -> str:
    t = float(sample_idx) / float(max(sample_rate, 1e-9))
    m = int(t // 60)
    return f"{m}:{t - 60.0 * m:06.3f}"


def explain_span(
    span: StateSpan,
    *,
    sample_rate: int,
    bpm_prior: Tuple[np.ndarray, np.ndarray],
    fallback_bpm: float,
    before_ms_by_key: Dict[Tuple[Optional[int], str], int],
    cfg: TimelineConfig = TimelineConfig(),
) -> List[str]:
    """Build hover tooltip lines for one ``StateSpan`` without re-running engine geometry."""
    sr = float(sample_rate)
    meas_ms = int(round(span.width / sr * 1000.0)) if span.width > 0 else 0
    t_ref = (span.s1 / sr) if (span.s1 is not None and span.source != "noise_repaired") else (span.center / sr)
    bpm = bpm_at_time(t_ref, bpm_prior, fallback_bpm)
    ivs = cardiac_intervals(bpm, cfg)

    expected_sec = {
        "S1": ivs.s1_nominal,
        "systole": ivs.s1_s2_nominal,
        "S2": ivs.s2_nominal,
        "diastole": ivs.s2_s1_nominal,
    }.get(span.state, ivs.s2_s1_nominal)
    expected_ms = int(round(expected_sec * 1000.0))

    notes: List[str] = []
    if span.source == "noise_repaired":
        notes.append("Regenerated inside HF-noise region (noise repair).")
    else:
        before_ms = before_ms_by_key.get((span.s1, span.state))
        if before_ms is not None and before_ms != meas_ms:
            notes.append(f"{span.state}: aligned to envelope bounds ({before_ms} ms -> {meas_ms} ms).")
        else:
            notes.append(f"{span.state}: duration {meas_ms} ms.")
        if span.state == "S2" and span.s2 is not None:
            if span.source == "nominal_s2":
                notes.append(
                    f"No audible S2: placed at {_mmssmmm(span.s2, sr)} from the expected systole "
                    f"({ivs.s1_s2_nominal:.3f}s)."
                )
            else:
                notes.append(f"S2 placed at {_mmssmmm(span.s2, sr)} by detector.")

    return describe({"expected_ms": expected_ms, "measured_ms": meas_ms, "notes": notes})


def explain_timeline(result: EngineResult, cfg: TimelineConfig = TimelineConfig()) -> List[List[str]]:
    """Return one hover-tooltip line list per real ``StateSpan`` in ``result.timeline``."""
    tl_res = result.timeline_result
    if tl_res is None:
        return []
    spans = tl_res.timeline.real_spans()
    if not spans:
        return []
    sr = result.sample_rate
    sr_f = float(sr)
    before_ms_by_key = {
        (sp.s1, sp.state): int(round(sp.width / sr_f * 1000.0))
        for sp in tl_res.spans_before
    }
    bpm_prior = (tl_res.bpm_prior_times, tl_res.bpm_prior)
    return [
        explain_span(
            sp,
            sample_rate=sr,
            bpm_prior=bpm_prior,
            fallback_bpm=tl_res.fallback_bpm,
            before_ms_by_key=before_ms_by_key,
            cfg=cfg,
        )
        for sp in spans
    ]
