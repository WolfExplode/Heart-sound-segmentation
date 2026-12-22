"""Composable pure in-memory analysis pipeline: AudioSignal -> EngineResult.

Stage flow (strict DAG, zero side-effect mutation of earlier stage outputs):
  1. condition_signal(AudioSignal, cfg.signal)          -> ConditionedSignal
  2. predict_states(signal.spectrogram, weights)        -> state probabilities
  3. detect_beats(signal, state_probs, cfg.decoder)     -> DetectionResult
  4. build_state_timeline(signal, detection, cfg.timeline) -> Optional[TimelineResult]
  5. calculate_metrics(final_s1, ...) + check_bpm_plausibility + find_defects
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from .beats import detect_beats
from .config import DEFAULT_CONFIG, EngineConfig
from .defects import Defect, check_bpm_plausibility, find_defects
from .metrics import calculate_metrics
from .models import load_frame_weights, predict_states
from .signal import condition_signal
from .timeline import StateTimeline, TimelineResult, build_state_timeline
from .types import (
    AudioSignal,
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    MetricsResult,
    QualityReport,
)

STAGE_CONDITIONED = "conditioned"
STAGE_DETECTED = "detected"
STAGE_TIMELINE = "timeline"

StageCallback = Callable[[str, Any], None]


@dataclass(frozen=True)
class EngineResult:
    """Immutable typed outputs of one complete PCG analysis run."""

    signal: ConditionedSignal
    detection: DetectionResult
    timeline_result: Optional[TimelineResult]
    metrics: Optional[MetricsResult]
    quality: QualityReport
    defects: Tuple[Defect, ...]
    detector_used: str = "learned"  # recorded in saved Analyses

    @property
    def ok(self) -> bool:
        return self.metrics is not None

    @property
    def timeline(self) -> Optional[StateTimeline]:
        return self.timeline_result.timeline if self.timeline_result is not None else None

    @property
    def s1_peaks(self) -> np.ndarray:
        if self.timeline_result is not None:
            return self.timeline_result.s1_peaks
        return self.detection.s1_peaks

    @property
    def attributions(self) -> Dict[int, BeatAttribution]:
        if self.timeline_result is not None:
            return self.timeline_result.reconciled_attributions
        return self.detection.attributions

    @property
    def sample_rate(self) -> int:
        return self.signal.sample_rate

    @property
    def duration_sec(self) -> float:
        return self.signal.duration_sec

    @property
    def bpm_summary(self) -> Optional[Dict[str, float]]:
        return self.metrics.bpm_summary if self.metrics is not None else None

    @property
    def peak_bpm_time_sec(self) -> Optional[float]:
        return self.metrics.peak_bpm_time_sec if self.metrics is not None else None

    @property
    def recovery_end_time_sec(self) -> Optional[float]:
        return self.metrics.recovery_end_time_sec if self.metrics is not None else None


class Pipeline:
    """Stage-by-stage composable PCG analysis pipeline."""

    def run_conditioning(self, audio: AudioSignal, cfg: EngineConfig = DEFAULT_CONFIG) -> ConditionedSignal:
        return condition_signal(audio, cfg.signal)

    def run_detection(self, signal: ConditionedSignal, cfg: EngineConfig = DEFAULT_CONFIG) -> DetectionResult:
        return detect_beats(signal, predict_states(signal.spectrogram, load_frame_weights()), cfg.decoder)

    def run_timeline(
        self,
        signal: ConditionedSignal,
        detection: DetectionResult,
        cfg: EngineConfig = DEFAULT_CONFIG,
    ) -> Optional[TimelineResult]:
        return build_state_timeline(signal, detection, cfg.timeline)

    def run(
        self,
        audio: AudioSignal,
        config: Optional[Union[EngineConfig, Dict[str, Any]]] = None,
        *,
        progress_callback: Optional[Callable[[str], None]] = None,
        on_stage: Optional[StageCallback] = None,
    ) -> EngineResult:
        if not isinstance(audio, AudioSignal):
            raise TypeError(f"Engine expects an in-memory AudioSignal (decode via pcg.audio), got {type(audio).__name__}")

        cfg = config if isinstance(config, EngineConfig) else EngineConfig.from_dict(config)

        def _ui(label: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(label)
                except Exception:
                    pass

        def _emit(stage: str, payload: Any) -> None:
            if on_stage is not None:
                on_stage(stage, payload)

        _ui("Conditioning signal & spectrogram...")
        signal = self.run_conditioning(audio, cfg)
        _emit(STAGE_CONDITIONED, signal)

        _ui("Detecting S1 & S2 cardiac cycles...")
        detection = self.run_detection(signal, cfg)
        _emit(STAGE_DETECTED, detection)

        _ui("Building canonical state timeline...")
        timeline_result = self.run_timeline(signal, detection, cfg)
        _emit(STAGE_TIMELINE, timeline_result)

        final_s1 = timeline_result.s1_peaks if timeline_result is not None else detection.s1_peaks
        reconciled = timeline_result.reconciled_attributions if timeline_result is not None else detection.attributions

        metrics: Optional[MetricsResult] = None
        if len(final_s1) < 2:
            quality = QualityReport(failed=True, reasons=("fewer than 2 S1 peaks detected",))
        else:
            metrics = calculate_metrics(
                final_s1, signal.sample_rate, signal.duration_sec, cfg.metrics,
                repaired_s1=timeline_result.timeline.repaired_s1_beats() if timeline_result is not None else None,
            )
            quality = check_bpm_plausibility(
                metrics.bpm_times_raw if metrics is not None else np.empty(0),
                metrics.instant_bpm_raw if metrics is not None else np.empty(0),
                signal.duration_sec,
                cfg.quality,
            )
            if quality.failed:
                logging.warning("BPM plausibility gate flagged run: %s", "; ".join(quality.reasons))

        timeline = timeline_result.timeline if timeline_result is not None else None
        defects = tuple(find_defects(timeline, reconciled, signal.sample_rate, signal.duration_sec, quality))

        return EngineResult(
            signal=signal,
            detection=detection,
            timeline_result=timeline_result,
            metrics=metrics,
            quality=quality,
            defects=defects,
        )


def run_analysis(
    audio: AudioSignal,
    config: Optional[Union[EngineConfig, Dict[str, Any]]] = None,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    on_stage: Optional[StageCallback] = None,
) -> EngineResult:
    """Analyze one in-memory PCG ``AudioSignal`` through the full pure engine pipeline."""
    return Pipeline().run(
        audio,
        config,
        progress_callback=progress_callback,
        on_stage=on_stage,
    )
