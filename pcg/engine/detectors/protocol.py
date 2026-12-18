"""Unified BeatDetector seam satisfied by LearnedDetector and HeuristicDetector."""
from __future__ import annotations

from typing import Optional, Protocol

from ..types import ConditionedSignal, DetectionResult, ProposalSet


class BeatDetector(Protocol):
    """Single detection seam: conditioned signal + candidate proposals -> S1/S2 beats."""

    name: str

    def detect(
        self,
        signal: ConditionedSignal,
        proposals: ProposalSet,
        *,
        start_bpm_hint: Optional[float] = None,
    ) -> DetectionResult: ...
