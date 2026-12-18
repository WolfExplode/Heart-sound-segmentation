"""Composable pure in-memory analysis pipeline: AudioSignal -> EngineResult.

Stage flow (strict DAG, zero side-effect mutation of earlier stage outputs):
  1. condition_signal(AudioSignal, cfg.signal)          -> ConditionedSignal
  2. predict_frames(signal.spectrogram, frame_weights)  -> Optional[frame_probs]
  3. build_proposals(signal, frame_probs, cfg.proposals)-> ProposalSet
  4. detector.detect(signal, proposals, start_bpm_hint) -> DetectionResult
  5. build_state_timeline(signal, detection, cfg.timeline) -> Optional[TimelineResult]
  6. calculate_metrics(final_s1, ...) + check_bpm_plausibility + find_defects
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from .config import DEFAULT_CONFIG, EngineConfig
from .defects import Defect, check_bpm_plausibility, find_defects
from .detectors import BeatDetector, HeuristicDetector
from .metrics import calculate_metrics
from .models import ModelBundle, predict_frames
from .proposals import build_proposals
from .signal import condition_signal
from .timeline import StateTimeline, TimelineResult, build_state_timeline
from .types import (
    AudioSignal,
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    MetricsResult,
    ProposalSet,
    QualityReport,
)

STAGE_CONDITIONED = "conditioned"
STAGE_PROPOSALS = "proposals"
STAGE_DETECTED = "detected"
STAGE_TIMELINE = "timeline"

StageCallback = Callable[[str, Any], None]


@dataclass(frozen=True)
class EngineResult:
    """Immutable typed outputs of one complete PCG analysis run."""

    signal: ConditionedSignal
    proposals: ProposalSet
    detection: DetectionResult
    timeline_result: Optional[TimelineResult]
    metrics: Optional[MetricsResult]
    quality: QualityReport
    defects: Tuple[Defect, ...]
    detector_used: str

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


def _resolve_detector(
    cfg: EngineConfig,
    models: Optional[ModelBundle],
    detector: Optional[BeatDetector],
) -> BeatDetector:
    if detector is not None:
        return detector
    if cfg.detector == "heuristic":
        return HeuristicDetector(cfg.heuristic, cfg.timeline)
    from .detectors.learned import LearnedDetector

    bundle = models if models is not None else ModelBundle.default()
    return LearnedDetector(config=cfg.decoder, timeline_config=cfg.timeline, models=bundle)


class Pipeline:
    """Stage-by-stage composable PCG analysis pipeline."""

    def __init__(
        self,
        *,
        models: Optional[ModelBundle] = None,
        detector: Optional[BeatDetector] = None,
    ):
        self.models = models
        self.detector = detector

    def run_conditioning(self, audio: AudioSignal, cfg: EngineConfig = DEFAULT_CONFIG) -> ConditionedSignal:
        return condition_signal(audio, cfg.signal)

    def run_proposals(
        self,
        signal: ConditionedSignal,
        cfg: EngineConfig = DEFAULT_CONFIG,
        *,
        use_frame_model: Optional[bool] = None,
    ) -> ProposalSet:
        should_run_cnn = (cfg.detector != "heuristic") if use_frame_model is None else use_frame_model
        frame_probs = None
        if should_run_cnn:
            bundle = self.models if self.models is not None else ModelBundle.default()
            if bundle.frame_weights is not None:
                frame_probs = predict_frames(signal.spectrogram, bundle.frame_weights)
        return build_proposals(signal, frame_probs, cfg.proposals)

    def run_detection(
        self,
        signal: ConditionedSignal,
        proposals: ProposalSet,
        cfg: EngineConfig = DEFAULT_CONFIG,
        *,
        start_bpm_hint: Optional[float] = None,
    ) -> DetectionResult:
        det = _resolve_detector(cfg, self.models, self.detector)
        return det.detect(signal, proposals, start_bpm_hint=start_bpm_hint)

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
        start_bpm_hint: Optional[float] = None,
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

        _ui("Extracting acoustic evidence & candidate peaks...")
        use_cnn = self.detector is None and cfg.detector != "heuristic"
        if self.detector is not None:
            use_cnn = getattr(self.detector, "uses_frame_model", True)
        proposals = self.run_proposals(signal, cfg, use_frame_model=use_cnn)
        _emit(STAGE_PROPOSALS, proposals)

        _ui("Detecting S1 & S2 cardiac cycles...")
        detection = self.run_detection(signal, proposals, cfg, start_bpm_hint=start_bpm_hint)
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
            metrics = calculate_metrics(final_s1, signal.sample_rate, signal.duration_sec, cfg.metrics)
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
            proposals=proposals,
            detection=detection,
            timeline_result=timeline_result,
            metrics=metrics,
            quality=quality,
            defects=defects,
            detector_used=detection.detector_name,
        )


def run_analysis(
    audio: AudioSignal,
    config: Optional[Union[EngineConfig, Dict[str, Any]]] = None,
    *,
    start_bpm_hint: Optional[float] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    on_stage: Optional[StageCallback] = None,
    models: Optional[ModelBundle] = None,
    detector: Optional[BeatDetector] = None,
) -> EngineResult:
    """Analyze one in-memory PCG ``AudioSignal`` through the full pure engine pipeline."""
    return Pipeline(models=models, detector=detector).run(
        audio,
        config,
        start_bpm_hint=start_bpm_hint,
        progress_callback=progress_callback,
        on_stage=on_stage,
    )
