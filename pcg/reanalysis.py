"""Selected-range reanalysis on an in-memory AudioSignal context window."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from pcg import analysis, annotation as an, audio
from pcg.engine import AudioSignal, run_analysis

DEFAULT_CONTEXT_SEC = 15.0


@dataclass(frozen=True)
class RangeResult:
    start: float
    end: float
    context_start: float
    context_end: float
    algorithm: str
    spans: an.Spans
    gate_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RangeResult":
        spans = tuple(an.Span(**s) for s in data["spans"])
        an.validate(spans)
        result = cls(**{**data, "spans": spans, "gate_reasons": tuple(data.get("gate_reasons", ()))})
        if not np.isfinite([result.start, result.end, result.context_start, result.context_end]).all():
            raise ValueError("invalid range result times")
        if not 0 <= result.context_start <= result.start < result.end <= result.context_end:
            raise ValueError("invalid range result bounds")
        if result.algorithm not in ("learned", "heuristic") or not spans:
            raise ValueError("range result has no sound labels or an unknown algorithm")
        if any(s.kind not in an.SOUNDS or s.start < result.start or s.end > result.end for s in spans):
            raise ValueError("range result contains labels outside the selection")
        return result


def run_range(
    recording_path: str | Path,
    start: float,
    end: float,
    *,
    channel: str = audio.CHANNEL_MIXED,
    context_sec: float = DEFAULT_CONTEXT_SEC,
    bpm_hint: Optional[float] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> RangeResult:
    if not np.isfinite([start, end, context_sec]).all() or not 0 <= start < end or context_sec < 0:
        raise ValueError("selection needs finite 0 <= start < end and nonnegative context")
    if channel not in (audio.CHANNEL_MIXED, audio.CHANNEL_LEFT, audio.CHANNEL_RIGHT):
        raise ValueError("choose one channel for a selected-range rerun")
    if bpm_hint is not None and (not np.isfinite(bpm_hint) or not 20 <= bpm_hint <= 300):
        raise ValueError("BPM hint must be between 20 and 300")

    if progress:
        progress("Loading selection and surrounding audio...")
    raw_audio, offset = audio.load_range(recording_path, max(0.0, start - context_sec), end + context_sec)
    context_end = offset + raw_audio.duration_sec
    if end > context_end + 1e-6:
        raise ValueError("selection extends beyond the recording")
    end = min(end, context_end)

    cfg = analysis.current_config()
    cfg = replace(cfg, signal=replace(cfg.signal, analysis_start_sec=0.0))
    sig = AudioSignal(raw_audio.channel(channel), raw_audio.sample_rate)
    res = run_analysis(sig, cfg, start_bpm_hint=bpm_hint, progress_callback=progress)
    sr = float(res.sample_rate)
    tl_spans = res.timeline.real_spans() if res.timeline is not None else []
    sounds = an.from_states(
        [s.start / sr + offset for s in tl_spans],
        [s.end / sr + offset for s in tl_spans],
        [s.state for s in tl_spans],
    )
    spans = an.clip_sounds(sounds, start, end)
    if not spans:
        raise ValueError("No S1/S2 sounds detected inside the selection; existing labels were kept")
    return RangeResult(start, end, offset, context_end, res.detector_used, spans, res.quality.reasons)
