"""HRV of one part of a Recording against another at the same heart rate, for agents and scripts.

Variability falls as the heart rate rises, so two parts can only be compared where they share a BPM. Each is cut into
40-beat windows, and only windows of the same ``BIN_BPM``-wide band are set against each other.

Two measures: RMSSD, the change from beat to beat, which mostly reflects breathing and the vagus nerve but is easily
drowned by timing noise; and SDNN, the spread around the window's trend, which includes slower swings and survives
several times as much noise.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, TextIO, Tuple

import numpy as np

from pcg import analysis, annotation, audio, query, recording_metadata
from pcg.engine import EngineConfig
from pcg.engine.beat_timing import refine_beat_times
from pcg.engine.config import MetricsConfig
from pcg.engine.math_utils import piece_slices
from pcg.engine.metrics import calculate_windowed_hrv, usable_intervals
from pcg.export import annotation_beats, annotation_bpm_curve, full_bpm_series
from pcg.present.traces import RR_ALL, RR_USED
from pcg.trend import FALLING, LEVEL, PLATEAU, RISING, TrendSegment, bpm_peak, bpm_trend

SCHEMA_VERSION = 1
BIN_BPM = 5.0
MIN_WINDOWS = 3  # that each side needs in the shared bands; they overlap, so this is about 50 beats

FALL_PLATEAU = "fall_vs_plateau_after"
RISE_FALL = "rise_vs_fall_after"
EARLY_LATE = "early_vs_late_plateau"  # of the same recovery
ACROSS_EFFORT = "plateau_before_vs_after_effort"
MEASURES = ("rmssd", "sdnn")
_UNMATCHED_SEC = 0.005  # error of a beat that could not be timed finely; matched beats moved 4.5 ms (18 recordings)
KINDS = (FALL_PLATEAU, RISE_FALL, EARLY_LATE, ACROSS_EFFORT)
STATUSES = ("ok", "no_segments", "not_analyzed", "error")
COMPARISON_FIELDS = (
    "kind", "measure", "result", "change_pct", "change_pct_without_noise", "matched_bpm_from", "matched_bpm_to",
    *(f"{side}_{name}" for side in "ab" for name in (
        "trend", "by_hand", "start_sec", "end_sec", "ms", "noise_ms", "bpm", "windows")),
    "warnings",
)


@dataclass(frozen=True)
class _Windows:
    """Sliding 40-beat windows; NaN *value* where too few beats are clean, or for RMSSD well timed."""

    start: np.ndarray  # seconds
    end: np.ndarray
    bpm: np.ndarray
    value: np.ndarray  # ms, without the part that a steadily rising or falling heart rate adds
    noise: np.ndarray  # ms to expect from timing errors alone

    def inside(self, start: float, end: float) -> "_Windows":
        return self.at((self.start >= start) & (self.end <= end))

    def at(self, keep: np.ndarray) -> "_Windows":
        return _Windows(*(getattr(self, name)[keep] for name in ("start", "end", "bpm", "value", "noise")))


def sliding(
    times: np.ndarray, trusted: np.ndarray, error: np.ndarray, cfg: MetricsConfig, cuts: Sequence[float] = (),
) -> Dict[str, _Windows]:
    """Each measure by the engine's own rules from S1 times, which intervals are trusted, and the expected errors."""
    cfg = replace(cfg, enable_hrv_frequency_domain=False)  # slow, and not needed
    size, step = int(cfg.hrv_window_size_beats), max(1, int(cfg.hrv_step_size_beats))
    usable = usable_intervals(times, cfg, trusted, cuts)
    rows: Dict[str, List[Tuple[float, ...]]] = {name: [] for name in MEASURES}
    for beats in piece_slices(times, cuts):
        t, err, ok = times[beats], error[beats], usable[beats.start : beats.stop - 1]
        found = calculate_windowed_hrv(t, 1, cfg, trusted[beats.start : beats.stop - 1], err)
        rr = 1000.0 * np.diff(t)
        for n in range(len(found.time)):
            i = n * step
            head = (t[i], t[i + size], found.bpm[n])
            rmssd = sdnn = np.nan
            if np.isfinite(found.sdnn[n]):
                k = np.flatnonzero(ok[i : i + size])
                y = rr[i : i + size][k]
                slope, base = np.polyfit(k, y, 1)
                sdnn = np.std(y - base - slope * k) or np.nan
                rmssd = np.sqrt(max((found.rmssdc[n] * 60.0 / found.bpm[n]) ** 2 - slope**2, 0.0)) or np.nan
            each = err[i : i + size + 1]
            fine = each[each <= cfg.hrv_max_timing_error_sec]
            # A change between two intervals is t2 - 2 t1 + t0, so it has six times the variance of one beat's time.
            rows["rmssd"].append((*head, rmssd, 1000.0 * np.sqrt(6.0 * np.mean(fine**2)) if len(fine) else np.nan))
            rows["sdnn"].append((*head, sdnn, 1000.0 * np.sqrt(2.0 * np.mean(np.minimum(each, _UNMATCHED_SEC) ** 2))))
    return {name: _Windows(*np.array(x, dtype=np.float64).reshape(-1, 5).T) for name, x in rows.items()}


def _change(a: np.ndarray, b: np.ndarray) -> float:
    return 100.0 * (float(np.exp(b - a)) - 1.0)


def compare(a: _Windows, b: _Windows) -> Dict[str, Any]:
    """How the measure in *b* differs from *a* in the BPM bands that both have, each band weighted by its scarcer side.

    A band counts with its median window, so that one stumble of the heart does not decide the result."""
    a, b = (w.at(np.isfinite(w.value)) for w in (a, b))
    if len(a.bpm) < MIN_WINDOWS or len(b.bpm) < MIN_WINDOWS:
        side = "both" if max(len(a.bpm), len(b.bpm)) < MIN_WINDOWS else "a" if len(a.bpm) < MIN_WINDOWS else "b"
        return {"result": f"too_few_clean_beats_in_{side}"}
    bands = [np.floor(w.bpm / BIN_BPM) for w in (a, b)]
    shared = np.intersect1d(*bands)
    counts = np.array([[np.sum(band == k) for k in shared] for band in bands])
    if not len(shared) or counts.sum(axis=1).min() < MIN_WINDOWS:
        return {"result": "no_shared_bpm"}
    weight = counts.min(axis=0) / counts.min(axis=0).sum()

    def average(band: np.ndarray, values: np.ndarray, middle=np.mean) -> float:
        return float(np.dot(weight, [middle(values[band == k]) for k in shared]))

    out: Dict[str, Any] = {
        "result": "ok", "matched_bpm_from": float(shared[0] * BIN_BPM), "matched_bpm_to": float((shared[-1] + 1) * BIN_BPM)}
    logs, noise = [], []
    for side, w, band, n in zip("ab", (a, b), bands, counts):
        logs.append(average(band, np.log(w.value), np.median))
        noise.append(average(band, w.noise**2))
        out.update({f"{side}_ms": round(float(np.exp(logs[-1])), 2), f"{side}_noise_ms": round(noise[-1] ** 0.5, 2),
                    f"{side}_bpm": round(average(band, w.bpm), 1), f"{side}_windows": int(n.sum())})
    out["change_pct"] = round(_change(*logs), 1)
    left = [np.exp(2.0 * x) - n for x, n in zip(logs, noise)]
    out["warnings"] = []
    if min(left) <= 0:
        out["warnings"].append("no more variability than timing noise alone would give")
    else:
        out["change_pct_without_noise"] = round(_change(*(0.5 * np.log(x) for x in left)), 1)
        if out["change_pct_without_noise"] * out["change_pct"] <= 0:
            out["warnings"].append("timing noise could explain the change")
    return out


def pairs(segments: Sequence[TrendSegment]) -> Iterator[Tuple[str, TrendSegment, TrendSegment]]:
    """The segments worth comparing, as (kind, earlier, later)."""
    for i, s in enumerate(segments):
        if s.trend == FALLING:
            rest = []
            for later in segments[i + 1 :]:
                if later.trend in (RISING, FALLING):
                    break
                rest.append(later)
            # Without a plateau marked by hand, the automatic level part stands in; one set by hand means "neither".
            after = [r for r in rest if r.trend == PLATEAU] or [r for r in rest if r.trend == LEVEL and not r.by_hand]
            if after:
                yield FALL_PLATEAU, s, after[0]
        elif s.trend == RISING:
            following = next((x for x in segments[i + 1 :] if x.trend in (RISING, FALLING)), None)
            if following is not None and following.trend == FALLING:
                yield RISE_FALL, s, following
    for a, b in combinations([s for s in segments if s.trend == PLATEAU], 2):
        effort = any(s.trend in (RISING, FALLING) and a.end <= s.start and s.end <= b.start for s in segments)
        yield ACROSS_EFFORT if effort else EARLY_LATE, a, b


def curves(windows: Dict[str, _Windows], cuts: Sequence[float] = ()) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Each measure against time, at the middle of its windows, with a NaN at each cut."""
    out = {}
    for name, w in windows.items():
        t = np.r_[0.5 * (w.start + w.end), cuts]
        order = np.argsort(t)
        out[name] = t[order], np.r_[w.value, np.full(len(cuts), np.nan)][order]
    return out


def analysis_beats(a: analysis.Analysis) -> Tuple[np.ndarray, np.ndarray]:
    """S1 times of an Analysis and which intervals between them its HRV counted."""
    every, used = a.trace(RR_ALL), a.trace(RR_USED)
    if every is None or not len(every.y):
        return np.empty(0), np.empty(0, dtype=bool)
    ends = np.asarray(every.times(), dtype=np.float64)
    starts = ends - np.asarray(every.y, dtype=np.float64)
    counted = np.zeros(len(ends), dtype=bool) if used is None else np.isin(ends, np.asarray(used.times()))
    times, trusted = [starts[0]], []
    for start, end, ok in zip(starts, ends, counted):
        if start - times[-1] > 0.05:  # no interval is stored across a cut
            times.append(start)
            trusted.append(False)
        times.append(end)
        trusted.append(bool(ok))
    return np.array(times), np.array(trusted, dtype=bool)


def _rounded(value: float) -> Optional[float]:
    return round(float(value), 2) if np.isfinite(value) else None


class _Reader:
    def __init__(self, lib: analysis.Library, source: str):
        self.lib, self.source = lib, source
        self.params = analysis.current_config_params()
        self.code = analysis.code_fingerprint()

    def read(self, path: Path) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "path": path.as_posix(), "status": "ok", "source": None, "fingerprint": None, "peak_sec": None,
            "warnings": [], "error": None, "segments": [], "comparisons": []}
        try:
            self._fill(rec, path)
        except Exception as exc:  # one unreadable file must not lose the other results
            rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
        return rec

    def _fill(self, rec: Dict[str, Any], path: Path) -> None:
        fp = rec["fingerprint"] = self.lib.fingerprints.get(path)
        marks = recording_metadata.trend_marks(recording_metadata.load(self.lib.root, fp))
        side = annotation.find_for_recording(path, fp) if self.source != "analysis" else None
        ann = a = None
        channel = audio.CHANNEL_MIXED
        if side is not None:
            ann = annotation.load(side)
            cuts, curve = ann.cuts, annotation_bpm_curve(ann.spans, self.params, ann.cuts)
            rec["source"] = "annotation"
        elif self.source == "annotation":
            raise ValueError("no Annotation beside the recording")
        else:
            saved = query.find_analysis(self.lib, fp)
            if saved is None:
                rec["status"] = "not_analyzed"
                return
            a = analysis.load(saved)
            a.stale_reasons = analysis.stale_reasons(a, self.params, self.code)
            a.compare_cuts(annotation.cuts_for_recording(path, fp))
            channel, cuts, curve = a.channel, a.cuts, full_bpm_series(a)
            rec["source"] = "analysis"
            rec["warnings"] += [f"outdated Analysis: {reason}" for reason in a.stale_reasons]
            rec["warnings"] += list((a.summary.get("gate") or {}).get("reasons") or [])

        segments = bpm_trend(*curve, marks, cuts)
        peak = bpm_peak(*curve, marks, cuts)
        rec["peak_sec"] = None if peak is None else _rounded(peak.time)
        todo = list(pairs(segments))
        if not todo:
            rec["status"] = "no_segments"
            return
        signal = audio.engine_signals(path, channel)[0][1]
        if ann is not None:
            times, trusted, error = annotation_beats(ann.spans, signal, cuts)
        else:
            times, trusted = analysis_beats(a)
            times, error = refine_beat_times(signal.samples, signal.sample_rate, times, cuts)
        windows = sliding(times, trusted, error, EngineConfig.from_dict(self.params).metrics, cuts)
        for s in segments:
            beats = (times >= s.start) & (times <= s.end)
            row = {"trend": s.trend, "by_hand": s.by_hand, "start_sec": _rounded(s.start), "end_sec": _rounded(s.end),
                   "start_bpm": _rounded(s.start_bpm), "end_bpm": _rounded(s.end_bpm), "beats": int(beats.sum()),
                   "median_timing_error_ms": _rounded(1000.0 * np.median(error[beats])) if beats.any() else None}
            for name, w in windows.items():
                own = w.inside(s.start, s.end)
                row["windows"], row[f"{name}_windows"] = len(own.bpm), int(np.isfinite(own.value).sum())
            rec["segments"].append(row)
        for kind, x, y in todo:
            for measure, w in windows.items():
                row = dict.fromkeys(COMPARISON_FIELDS)
                row.update(kind=kind, measure=measure, warnings=[])
                for name, s in (("a", x), ("b", y)):
                    row.update({f"{name}_trend": s.trend, f"{name}_by_hand": s.by_hand,
                                f"{name}_start_sec": _rounded(s.start), f"{name}_end_sec": _rounded(s.end)})
                row.update(compare(w.inside(x.start, x.end), w.inside(y.start, y.end)))
                rec["comparisons"].append(row)


def run(paths: List[Path], lib: analysis.Library, *, source: str = "auto", jobs: int = 1) -> List[Dict[str, Any]]:
    """One record per path, in the given order. Nothing is written but the library's fingerprint cache."""
    reader = _Reader(lib, source)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(reader.read, paths))


def summarize(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per kind and measure, how many Recordings changed which way. Each counts once: the median of its comparisons."""
    out = []
    for kind in KINDS:
        for measure in MEASURES:
            rows = [[c for c in r["comparisons"] if (c["kind"], c["measure"]) == (kind, measure)] for r in records]
            found = [c for row in rows for c in row]
            each = [float(np.median([c["change_pct"] for c in row if c["result"] == "ok"]))
                    for row in rows if any(c["result"] == "ok" for c in row)]
            out.append({
                "kind": kind, "measure": measure, "comparisons": len(found),
                "measured": sum(c["result"] == "ok" for c in found),
                "with_warnings": sum(bool(c["warnings"]) for c in found), "recordings": len(each),
                "median_change_pct": round(float(np.median(each)), 1) if each else None,
                "lower_in_b": sum(x < 0 for x in each), "higher_in_b": sum(x > 0 for x in each)})
    return out


def document(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "counts": {"found": len(records), **{s: sum(r["status"] == s for r in records) for s in STATUSES}},
        "summary": summarize(records),
        "recordings": records,
    }


def write(doc: Dict[str, Any], fmt: str, out: TextIO) -> None:
    """JSON, or CSV with one row per comparison."""
    if fmt == "json":
        query.write(doc, fmt, out)
        return
    w = csv.DictWriter(out, ("path", "source", *COMPARISON_FIELDS), lineterminator="\n")
    w.writeheader()
    for r in doc["recordings"]:
        for c in r["comparisons"]:
            w.writerow({"path": r["path"], "source": r["source"], **c, "warnings": "; ".join(c["warnings"])})
