"""Composable pure in-memory analysis pipeline: AudioSignal -> EngineResult.

Stage flow (strict DAG, zero side-effect mutation of earlier stage outputs):
  1. condition_signal(AudioSignal, cfg.signal)          -> ConditionedSignal
  2. predict_states(signal.spectrogram, weights)        -> state probabilities
  3. detect_beats(signal, state_probs, cfg.decoder)     -> DetectionResult
  4. calculate_metrics(detection.s1_peaks, ...) + check_bpm_plausibility + find_defects

A recording with cuts goes through 1-3 one piece at a time, as if each were a recording of its own, and nothing
in 4 is measured across a cut.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .beats import detect_beats, join_detections
from .config import DEFAULT_CONFIG, EngineConfig
from .defects import Defect, check_bpm_plausibility, find_defects
from .beat_timing import refine_beat_times
from .metrics import beat_support, calculate_metrics
from .models import load_networks, predict_states
from .signal import condition_pieces, join_pieces
from .types import (
    AudioSignal,
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    MetricsResult,
    QualityReport,
    StateTimeline,
)

STAGE_CONDITIONED = "conditioned"
STAGE_DETECTED = "detected"

StageCallback = Callable[[str, Any], None]


@dataclass(frozen=True)
class EngineResult:
    """Immutable typed outputs of one complete PCG analysis run."""

    signal: ConditionedSignal
    detection: DetectionResult
    metrics: Optional[MetricsResult]
    quality: QualityReport
    defects: Tuple[Defect, ...]
    detector_used: str = "learned"  # recorded in saved Analyses

    @property
    def ok(self) -> bool:
        return self.metrics is not None

    @property
    def timeline(self) -> Optional[StateTimeline]:
        return self.detection.timeline

    @property
    def s1_peaks(self) -> np.ndarray:
        return self.detection.s1_peaks

    @property
    def attributions(self) -> Dict[int, BeatAttribution]:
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

    def run_detection(self, signal: ConditionedSignal, cfg: EngineConfig = DEFAULT_CONFIG) -> DetectionResult:
        return detect_beats(signal, predict_states(signal.spectrogram, load_networks()), cfg.decoder)

    def run(
        self,
        audio: AudioSignal,
        config: Optional[Union[EngineConfig, Dict[str, Any]]] = None,
        *,
        cuts: Sequence[float] = (),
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
        pieces = condition_pieces(audio, cuts, cfg.signal)
        signal = join_pieces(pieces)
        _emit(STAGE_CONDITIONED, signal)

        _ui("Detecting S1 & S2 cardiac cycles...")
        detection = join_detections([self.run_detection(piece, cfg) for piece in pieces], pieces)
        _emit(STAGE_DETECTED, detection)

        metrics: Optional[MetricsResult] = None
        if len(detection.s1_peaks) < 2:
            quality = QualityReport(failed=True, reasons=("fewer than 2 S1 peaks detected",))
        else:
            support = beat_support(
                detection.s1_peaks, signal.sample_rate, detection.state_probs, signal.frame_rate, cfg.metrics)
            # Timed on the recording itself, on the engine's clock, which starts after any skipped start.
            skipped = int(round(max(0.0, cfg.signal.analysis_start_sec) * audio.sample_rate))
            beat_times, timing_error = refine_beat_times(
                audio.samples[skipped:], audio.sample_rate, detection.s1_peaks / signal.sample_rate, signal.cuts)
            metrics = calculate_metrics(
                detection.s1_peaks, signal.sample_rate, signal.duration_sec, cfg.metrics, support=support,
                beat_times=beat_times, timing_error=timing_error, cuts=signal.cuts)
            quality = check_bpm_plausibility(
                metrics.bpm_times_raw if metrics is not None else np.empty(0),
                metrics.instant_bpm_raw if metrics is not None else np.empty(0),
                signal.duration_sec,
                cfg.quality,
                confidence=detection.confidence,
                cuts=signal.cuts,
            )
            if quality.failed:
                logging.warning("BPM plausibility gate flagged run: %s", "; ".join(quality.reasons))

        defects = tuple(find_defects(
            detection.timeline, detection.attributions, signal.sample_rate, signal.duration_sec, quality, signal.cuts,
        ))

        return EngineResult(
            signal=signal,
            detection=detection,
            metrics=metrics,
            quality=quality,
            defects=defects,
        )


def run_analysis(
    audio: AudioSignal,
    config: Optional[Union[EngineConfig, Dict[str, Any]]] = None,
    *,
    cuts: Sequence[float] = (),
    progress_callback: Optional[Callable[[str], None]] = None,
    on_stage: Optional[StageCallback] = None,
) -> EngineResult:
    """Analyze one in-memory PCG ``AudioSignal`` through the full pure engine pipeline.

    *cuts* are the times in seconds at which the audio is not continuous, such as a jump cut in a video.
    """
    return Pipeline().run(
        audio,
        config,
        cuts=cuts,
        progress_callback=progress_callback,
        on_stage=on_stage,
    )
