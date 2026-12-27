"""Heart rate of many Recordings as plain records, for agents and scripts.

An Annotation beside the Recording is preferred over its Analysis, because a person checked it.
Every record has the same keys (``FIELDS``); unknown values are ``None``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, TextIO, Tuple

import numpy as np

from pcg import analysis, annotation, audio, batch
from pcg.export import annotation_bpm_curve, reported_bpm_series

SCHEMA_VERSION = 1
SOURCES = ("auto", "annotation", "analysis")
LOW_COVERAGE = 0.8
_GRID_SEC = 0.05

FIELDS = (
    "path", "status", "source", "max_bpm", "max_bpm_time_sec", "min_bpm", "min_bpm_time_sec", "mean_bpm",
    "bpm_coverage", "duration_sec", "warnings", "stale", "confidence", "channel", "fingerprint", "error",
)
STATUSES = ("ok", "no_bpm", "not_analyzed", "error")


def select(paths: Iterable[str], patterns: Iterable[str] = ()) -> List[Path]:
    """Recordings under *paths* whose path below the given folder matches any of *patterns*, ignoring case."""
    roots = [Path(p) for p in paths]
    found = batch.collect(roots)
    rxs = [re.compile(p, re.IGNORECASE) for p in patterns]
    if not rxs:
        return found

    def label(p: Path) -> str:
        root = next((r for r in roots if r != p and p.is_relative_to(r)), p.parent)
        return p.relative_to(root).as_posix()

    return [p for p in found if any(rx.search(label(p)) for rx in rxs)]


def bpm_stats(times: np.ndarray, bpm: np.ndarray, start: float, end: float) -> Dict[str, Optional[float]]:
    """Statistics of a smoothed BPM curve between *start* and *end*; NaN marks stretches without BPM."""
    out: Dict[str, Optional[float]] = dict.fromkeys(
        ("max_bpm", "max_bpm_time_sec", "min_bpm", "min_bpm_time_sec", "mean_bpm"))
    out["bpm_coverage"] = 0.0
    if len(times) == 0 or end <= start:
        return out
    grid = np.arange(start, end, _GRID_SEC)
    y = np.interp(grid, times, bpm, left=np.nan, right=np.nan)
    known = np.isfinite(y)
    if not known.any():
        return out
    hi, lo = int(np.nanargmax(y)), int(np.nanargmin(y))
    out.update(
        max_bpm=round(float(y[hi]), 1), max_bpm_time_sec=round(float(grid[hi]), 2),
        min_bpm=round(float(y[lo]), 1), min_bpm_time_sec=round(float(grid[lo]), 2),
        mean_bpm=round(float(np.mean(y[known])), 1), bpm_coverage=round(float(np.mean(known)), 3),
    )
    return out


def find_analysis(lib: analysis.Library, fingerprint: str) -> Optional[Path]:
    return lib.latest(fingerprint, audio.CHANNEL_MIXED) or lib.latest(fingerprint)


def _finish(rec: Dict[str, Any], times, bpm, duration: float, start: float, end: Optional[float]) -> None:
    stop = duration if end is None else min(end, duration)
    rec.update(bpm_stats(np.asarray(times), np.asarray(bpm), start, stop), duration_sec=round(float(duration), 2))
    rec["status"] = "ok" if rec["max_bpm"] is not None else "no_bpm"
    if rec["status"] == "ok" and rec["bpm_coverage"] < LOW_COVERAGE:
        rec["warnings"].append(f"BPM is known for only {100 * rec['bpm_coverage']:.0f}% of the time")


class _Reader:
    def __init__(self, lib: analysis.Library, source: str, start: float, end: Optional[float]):
        self.lib, self.source, self.start, self.end = lib, source, start, end
        self.params = analysis.current_config_params()
        self.code = analysis.code_fingerprint()

    def read(self, path: Path) -> Dict[str, Any]:
        rec: Dict[str, Any] = {**dict.fromkeys(FIELDS), "path": path.as_posix(), "warnings": []}
        try:
            self._fill(rec, path)
        except Exception as exc:  # one unreadable file must not lose the other results
            rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
        return rec

    def _fill(self, rec: Dict[str, Any], path: Path) -> None:
        fp = rec["fingerprint"] = self.lib.fingerprints.get(path)
        if self.source != "analysis":
            side = annotation.find_for_recording(path, fp)
            if side is not None:
                ann = annotation.load(side)
                rec["source"] = "annotation"
                _finish(rec, *annotation_bpm_curve(ann.spans, self.params, ann.cuts), ann.duration_sec, self.start, self.end)
                if rec["status"] == "ok" or self.source == "annotation":
                    return
                rec.update(source=None, warnings=[])
            elif self.source == "annotation":
                rec.update(status="error", error="no Annotation beside the recording")
                return
        saved = find_analysis(self.lib, fp)
        if saved is None:
            rec["status"] = "not_analyzed"
            return
        a = analysis.load(saved)
        a.stale_reasons = analysis.stale_reasons(a, self.params, self.code)
        a.compare_cuts(annotation.cuts_for_recording(path, fp))
        gate = a.summary.get("gate") or {}
        rec.update(source="analysis", channel=a.channel, warnings=list(gate.get("reasons") or []),
                   confidence=(gate.get("metrics") or {}).get("confidence"),
                   stale=a.is_stale)
        if rec["confidence"] is not None:
            rec["confidence"] = round(float(rec["confidence"]), 3)
        times, bpm = reported_bpm_series(a)
        certain = a.trace("BPM")
        if certain is not None and np.isfinite(bpm).sum() > np.isfinite(certain.y).sum():
            rec["warnings"].append("the detector doubts most of this BPM curve")
        _finish(rec, times, bpm, a.duration_sec, self.start, self.end)


def query(
    paths: List[Path],
    lib: analysis.Library,
    *,
    source: str = "auto",
    start: float = 0.0,
    end: Optional[float] = None,
    analyze: bool = False,
    jobs: int = 1,
    on_done: Optional[Callable[[batch.JobResult], None]] = None,
) -> List[Dict[str, Any]]:
    """One record per path. With *analyze*, Recordings without a current result are run first."""
    reader = _Reader(lib, source, start, end)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        records = list(pool.map(reader.read, paths))
    if analyze and source != "annotation":
        todo = [i for i, r in enumerate(records) if r["status"] == "not_analyzed" or r["stale"]]
        results = batch.run(
            [batch.Job(str(paths[i])) for i in todo], batch.RunSettings(jobs=jobs), lib, on_done=on_done)
        errors = {r.path: r.error for r in results if not r.ok}
        for i in todo:
            records[i] = reader.read(paths[i])
            if str(paths[i]) in errors:
                records[i].update(status="error", error=errors[str(paths[i])])
    return records


def highest(records: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    ranked = [r for r in records if r["max_bpm"] is not None]
    return sorted(ranked, key=lambda r: r["max_bpm"], reverse=True)[:n]


def document(
    records: List[Dict[str, Any]], window: Tuple[float, Optional[float]], top: Optional[int] = None,
) -> Dict[str, Any]:
    counts = {"found": len(records), **{s: sum(r["status"] == s for r in records) for s in STATUSES}}
    return {
        "schema_version": SCHEMA_VERSION,
        "window": {"from_sec": window[0], "to_sec": window[1]},
        "counts": counts,
        "recordings": records if top is None else highest(records, top),
    }


def write(doc: Dict[str, Any], fmt: str, out: TextIO) -> None:
    if fmt == "json":
        # ASCII escapes survive a Windows pipe that is not UTF-8.
        json.dump(doc, out, indent=1, allow_nan=False)
        out.write("\n")
        return
    w = csv.DictWriter(out, FIELDS, lineterminator="\n")
    w.writeheader()
    for r in doc["recordings"]:
        w.writerow({**r, "warnings": "; ".join(r["warnings"])})
