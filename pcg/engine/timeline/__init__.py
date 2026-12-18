"""Canonical StateTimeline partition and policy-driven Pass 3 builder."""
from .bounds import find_transient_bounds, paint_cycle_boundaries, resolve_boundary_overlap
from .builder import TimelineResult, build_state_timeline
from .model import StateTimeline, clamp_spans, make_sequential_spans
from .repair import (
    active_noise_intervals,
    frequent_s1_noise_overlap,
    merge_sorted_intervals,
    noise_sample_intervals,
    repair_hf_noise,
)

__all__ = [
    "StateTimeline",
    "TimelineResult",
    "active_noise_intervals",
    "build_state_timeline",
    "clamp_spans",
    "find_transient_bounds",
    "frequent_s1_noise_overlap",
    "make_sequential_spans",
    "merge_sorted_intervals",
    "noise_sample_intervals",
    "paint_cycle_boundaries",
    "repair_hf_noise",
    "resolve_boundary_overlap",
]
