"""Pure in-memory NumPy/SciPy PCG analysis engine: AudioSignal in, EngineResult out.

Zero disk I/O, zero subprocesses, zero pandas/librosa/Qt/pydub, zero UI tooltip prose.
Enforced by tests/test_engine_boundary.py.
"""
from .config import (
    DEFAULT_CONFIG,
    DecoderConfig,
    EngineConfig,
    MetricsConfig,
    QualityConfig,
    SignalConfig,
    TimelineConfig,
)
from .defects import Defect
from .pipeline import (
    EngineResult,
    Pipeline,
    STAGE_CONDITIONED,
    STAGE_DETECTED,
    run_analysis,
)
from .types import (
    AudioSignal,
    BeatAttribution,
    ConditionedSignal,
    DetectionResult,
    MetricsResult,
    NoiseSegment,
    PeakType,
    QualityReport,
    StateSpan,
    StateTimeline,
    WindowedHrv,
)

__all__ = [
    "AudioSignal",
    "BeatAttribution",
    "ConditionedSignal",
    "DEFAULT_CONFIG",
    "DecoderConfig",
    "Defect",
    "DetectionResult",
    "EngineConfig",
    "EngineResult",
    "MetricsConfig",
    "MetricsResult",
    "NoiseSegment",
    "PeakType",
    "Pipeline",
    "QualityConfig",
    "QualityReport",
    "STAGE_CONDITIONED",
    "STAGE_DETECTED",
    "SignalConfig",
    "StateSpan",
    "StateTimeline",
    "TimelineConfig",
    "WindowedHrv",
    "run_analysis",
]
