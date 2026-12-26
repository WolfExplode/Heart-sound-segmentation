"""How far the BPM curve the app draws is from the curve it would draw if every beat were right.

Both curves go through the engine's own smoothing, so a difference comes from the beats alone. Calling S2 an S1
for a while keeps the rhythm and costs almost nothing here; a missed or extra beat does.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pcg.engine import EngineConfig
from pcg.engine.math_utils import STANDARD_DT_SEC
from pcg.engine.metrics import smooth_bpm
from pcg.engine.types import MetricsResult

TOLERANCE_BPM = 5.0
EXTREME_TOLERANCE_BPM = 10.0
EDGE_SEC = 1.0  # the smoothing reaches past the labelled stretch, so its ends are not compared
_MIN_POINTS = int(round(1.0 / STANDARD_DT_SEC))
_JOIN_SEC = 2.0

Window = Tuple[float, float]


def true_curve(
    s1: Sequence[float], windows: Sequence[Window], duration_sec: float, cfg: EngineConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """The reference BPM curve on the engine's time grid, NaN outside the labelled *windows*."""
    beats = np.sort(np.asarray(s1, dtype=np.float64))
    ends, bpm, inside = [], [], []
    for a, b in windows:
        t = beats[(beats >= a) & (beats <= b)]
        rr = np.diff(t)
        ok = (rr > 1e-6) & (rr <= cfg.metrics.bpm_max_gap_sec)
        if ok.any():
            ends.append(t[1:][ok])
            bpm.append(60.0 / rr[ok])
            inside.append((t[0] + EDGE_SEC, t[-1] - EDGE_SEC))
    if not ends:
        return np.empty(0), np.empty(0)
    curve = smooth_bpm(np.concatenate(ends), np.concatenate(bpm), duration_sec, cfg.metrics)
    known = np.zeros(len(curve.grid), dtype=bool)
    for a, b in inside:
        known |= (curve.grid >= a) & (curve.grid <= b)
    return curve.grid, np.where(known, curve.bpm, np.nan)


def _kind(truth: float, drawn: float) -> str:
    ratio = drawn / truth
    if ratio > 1.7:
        return "about double"
    if ratio < 0.6:
        return "about half"
    return "too high" if ratio > 1 else "too low"


def _deviations(t: np.ndarray, truth: np.ndarray, drawn: np.ndarray, solid: np.ndarray) -> List[Dict[str, Any]]:
    """Stretches where the drawn curve is off by more than the tolerance; close ones are joined."""
    off = np.flatnonzero(np.abs(drawn - truth) > TOLERANCE_BPM)
    if not len(off):
        return []
    out = []
    for i in np.split(off, np.flatnonzero(np.diff(t[off]) > _JOIN_SEC) + 1):
        worst = i[np.argmax(np.abs(drawn[i] - truth[i]))]
        out.append({
            "start": round(float(t[i[0]]), 1), "end": round(float(t[i[-1]]), 1),
            "true_bpm": round(float(truth[worst]), 1), "drawn_bpm": round(float(drawn[worst]), 1),
            "kind": _kind(float(truth[worst]), float(drawn[worst])),
            "marked_uncertain": round(float(np.mean(~solid[i])), 2),
            "off_sec": round(len(i) * STANDARD_DT_SEC, 1),
        })
    return out


def compare_curves(
    s1: Sequence[float], windows: Sequence[Window], duration_sec: float, metrics: Optional[MetricsResult],
    cfg: EngineConfig,
) -> Optional[Dict[str, Any]]:
    """Errors in BPM of the drawn curve, or None if the labels do not give a curve to compare with."""
    grid, truth = true_curve(s1, windows, duration_sec, cfg)
    at = np.flatnonzero(np.isfinite(truth))
    if len(at) < _MIN_POINTS:
        return None
    t, truth = grid[at], truth[at]

    def drawn(values: np.ndarray) -> np.ndarray:
        return np.interp(t, metrics.bpm_times, values, left=np.nan, right=np.nan)

    none = np.full(len(t), np.nan)
    whole, solid = (none, none) if metrics is None or not len(metrics.bpm_times) else (
        drawn(metrics.full_bpm), drawn(metrics.smoothed_bpm))
    out: Dict[str, Any] = {"points": len(t)}
    for name, y in (("all", whole), ("solid", solid)):
        known = np.isfinite(y)
        error = np.abs(y - truth)[known]
        out[name] = {
            "known": int(known.sum()), "error_sum": float(error.sum()),
            "within": int((error <= TOLERANCE_BPM).sum()),
            "max_error": float(y[known].max() - truth.max()) if known.any() else None,
            "min_error": float(y[known].min() - truth.min()) if known.any() else None,
        }
    out["deviations"] = _deviations(t, truth, whole, np.isfinite(solid))
    return out


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Cohort figures. Every recording counts equally, except where the name says ``pooled``."""
    scored = [(r["file"], r["curve"]) for r in rows if r.get("curve")]
    if not scored:
        return {"files": 0}
    out: Dict[str, Any] = {"files": len(scored), "hours": round(sum(c["points"] for _, c in scored) * STANDARD_DT_SEC / 3600, 2)}
    for name in ("all", "solid"):
        have = [c for _, c in scored if c[name]["known"]]
        pooled = {k: sum(c[name][k] for _, c in scored) for k in ("known", "error_sum", "within")}
        total = sum(c["points"] for _, c in scored)

        def extreme(key: str) -> Optional[float]:
            wrong = sum(abs(c[name][key]) > EXTREME_TOLERANCE_BPM for c in have)
            return round(100.0 * wrong / len(have), 2) if have else None

        per_file = [c[name]["error_sum"] / c[name]["known"] for c in have]
        out[name] = {
            "mean_error": round(float(np.mean(per_file)), 3) if have else None,
            "median_error": round(float(np.median(per_file)), 3) if have else None,
            # A blank where the BPM is known counts as wrong for the whole curve, but not for its solid part
            "within_5bpm_pct": round(100.0 * float(np.mean(
                [c[name]["within"] / (c["points"] if name == "all" else c[name]["known"]) for c in have] or [0.0]
            )) * (len(have) / len(scored) if name == "all" else 1.0), 2),
            "shown_pct": round(100.0 * float(np.mean([c[name]["known"] / c["points"] for _, c in scored])), 2),
            "max_off_pct": extreme("max_error"),
            "min_off_pct": extreme("min_error"),
            "pooled_mean_error": round(pooled["error_sum"] / pooled["known"], 3) if pooled["known"] else None,
            "pooled_within_5bpm_pct": round(100.0 * pooled["within"] / (total if name == "all" else max(1, pooled["known"])), 2),
        }
    found = [{"file": f, **d} for f, c in scored for d in c["deviations"]]
    kinds: Dict[str, float] = {}
    for d in found:
        kinds[d["kind"]] = round(kinds.get(d["kind"], 0.0) + d["off_sec"], 1)
    out["off_sec_by_kind"] = dict(sorted(kinds.items()))
    out["deviations"] = sorted(found, key=lambda d: -abs(d["drawn_bpm"] - d["true_bpm"]) * d["off_sec"])
    return out
