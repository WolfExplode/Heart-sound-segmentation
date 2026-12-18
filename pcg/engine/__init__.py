"""Pure in-memory NumPy/SciPy PCG analysis engine: AudioSignal in, EngineResult out.

Zero disk I/O, zero subprocesses, zero pandas/librosa/Qt/pydub, zero UI tooltip prose.
Enforced by tests/test_engine_boundary.py.
"""
from .config import (
    DEFAULT_CONFIG,
    DecoderConfig,
    EngineConfig,
    HeuristicConfig,
    MetricsConfig,
    ProposalConfig,
    QualityConfig,
    SignalConfig,
    TimelineConfig,
)
from .defects import Defect
from .detectors import BeatDetector, HeuristicDetector
from .models import ModelBundle
from .pipeline import (
    EngineResult,
    Pipeline,
    STAGE_CONDITIONED,
    STAGE_DETECTED,
    STAGE_PROPOSALS,
    STAGE_TIMELINE,
    run_analysis,
)
from .timeline import StateTimeline, TimelineResult
from .types import (
    AudioSignal,
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    MetricsResult,
    NoiseSegment,
    PeakType,
    PhaseCurves,
    ProposalSet,
    QualityReport,
    StateSpan,
    WindowedHrv,
)

__all__ = [
    "AudioSignal",
    "BeatAttribution",
    "BeatDetector",
    "ConditionedSignal",
    "DEFAULT_CONFIG",
    "DecoderConfig",
    "Defect",
    "DetectionResult",
    "EngineConfig",
    "EngineResult",
    "HeuristicConfig",
    "HeuristicDetector",
    "MetricsConfig",
    "MetricsResult",
    "ModelBundle",
    "NoiseSegment",
    "PeakType",
    "PhaseCurves",
    "Pipeline",
    "ProposalConfig",
    "ProposalSet",
    "QualityConfig",
    "QualityReport",
    "STAGE_CONDITIONED",
    "STAGE_DETECTED",
    "STAGE_PROPOSALS",
    "STAGE_TIMELINE",
    "SignalConfig",
    "StateSpan",
    "StateTimeline",
    "TimelineConfig",
    "TimelineResult",
    "WindowedHrv",
    "run_analysis",
]
