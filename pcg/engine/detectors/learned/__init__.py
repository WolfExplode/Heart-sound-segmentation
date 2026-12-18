"""Heuristic-free LearnedDetector package: features, spectral fingerprint, lenses, DP, S2 placement."""
from .cycle_dp import center_selected_s1, decode_cycles, short_cycle_cost
from .detector import LearnedDetector
from .features import FeatureTable, S2_LAGS, build_s1_features, build_s2_cycle_features, frame_peak_features
from .fingerprint import recording_fingerprint_scores
from .lenses import score_candidates
from .s2_placer import place_s2_in_cycles

__all__ = [
    "FeatureTable",
    "LearnedDetector",
    "S2_LAGS",
    "build_s1_features",
    "build_s2_cycle_features",
    "center_selected_s1",
    "decode_cycles",
    "frame_peak_features",
    "place_s2_in_cycles",
    "recording_fingerprint_scores",
    "score_candidates",
    "short_cycle_cost",
]
