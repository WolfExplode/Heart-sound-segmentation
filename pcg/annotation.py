"""Annotations: the human-verified ground truth for one Recording.

An Annotation stores S1, S2, Noisy, and No-heartbeat-audio spans, never overlapping.
Systole and diastole are the gaps between sounds; an S1 followed by another S1 is a
cycle whose S2 was inaudible (Lone S1). Cuts are instants at which the recording is not continuous, for
example a jump cut in a video; nothing is measured across them. Every edit is a pure function `spans -> spans`
preserving the sorted, non-overlapping invariant.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from pcg.engine.math_utils import piece_slices, spans_cut

S1 = "S1"
S2 = "S2"
NOISY = "noisy"
NO_HEARTBEAT = "no_heartbeat"
SOUNDS = (S1, S2)
REGIONS = (NOISY, NO_HEARTBEAT)
KINDS = SOUNDS + REGIONS

ORIGIN_ALGORITHM = "algorithm"
ORIGIN_HAND = "hand"
INFERRED_S2 = "nominal_s2"  # StateSpan.source of an S2 nobody heard

FORMAT_VERSION = 1
SUFFIX = ".annotation.json"
_EPS = 1e-6
_MIN_SPAN = 1e-3


@dataclass(frozen=True)
class Span:
    kind: str
    start: float
    end: float
    origin: str = ORIGIN_HAND
    clipped: bool = False

    @property
    def center(self) -> float:
        return 0.5 * (self.start + self.end)

    def overlaps(self, a: float, b: float) -> bool:
        return self.start < b - _EPS and a < self.end - _EPS


Spans = Tuple[Span, ...]
Cuts = Tuple[float, ...]  # seconds, sorted


@dataclass(frozen=True)
class Annotation:
    fingerprint: str
    duration_sec: float
    filename_hint: str
    spans: Spans = ()
    cuts: Cuts = ()

    def with_spans(self, spans: Spans) -> "Annotation":
        return replace(self, spans=spans)


class InvariantError(ValueError):
    pass


def validate(spans: Sequence[Span]) -> None:
    prev: Optional[Span] = None
    for s in spans:
        if s.kind not in KINDS:
            raise InvariantError(f"unknown span kind {s.kind!r}")
        if not s.end - s.start > 0:
            raise InvariantError(f"empty span {s}")
        if prev is not None and s.start < prev.end - _EPS:
            raise InvariantError(f"overlap: {prev} / {s}")
        prev = s


def _normalize(spans: Iterable[Span]) -> Spans:
    out: List[Span] = []
    for s in sorted(spans, key=lambda s: (s.start, s.end)):
        if s.end - s.start < _MIN_SPAN:
            continue
        if out and s.kind in REGIONS and out[-1].kind == s.kind and s.start <= out[-1].end + _EPS:
            last = out[-1]
            out[-1] = replace(last, end=max(last.end, s.end), origin=ORIGIN_HAND)
            continue
        out.append(s)
    result = tuple(out)
    validate(result)
    return result


def _cut_region(span: Span, a: float, b: float) -> List[Span]:
    parts = []
    if span.start < a - _EPS:
        parts.append(replace(span, end=min(span.end, a)))
    if span.end > b + _EPS:
        parts.append(replace(span, start=max(span.start, b)))
    return parts


def place_sound(
    spans: Spans, kind: str, center: float, length: float, duration: float, origin: str = ORIGIN_HAND,
) -> Spans:
    if kind not in SOUNDS:
        raise ValueError(kind)
    a = max(0.0, center - length / 2.0)
    b = min(duration, center + length / 2.0)
    if b - a < _MIN_SPAN:
        return spans
    kept: List[Span] = []
    for s in spans:
        if not s.overlaps(a, b):
            kept.append(s)
        elif s.kind in REGIONS:
            kept.extend(_cut_region(s, a, b))
    kept.append(Span(kind, a, b, origin))
    return _normalize(kept)


def paint_noisy(spans: Spans, a: float, b: float, duration: float) -> Spans:
    return paint_region(spans, NOISY, a, b, duration)


def paint_region(spans: Spans, kind: str, a: float, b: float, duration: float) -> Spans:
    if kind not in REGIONS:
        raise ValueError(kind)
    a, b = max(0.0, min(a, b)), min(duration, max(a, b))
    if b - a < _MIN_SPAN:
        return spans
    kept: List[Span] = []
    for s in spans:
        if s.kind == kind or not s.overlaps(a, b):
            kept.append(s)
        elif s.kind in REGIONS:
            kept.extend(_cut_region(s, a, b))
    kept.append(Span(kind, a, b, ORIGIN_HAND))
    return _normalize(kept)


def resize_noisy(spans: Spans, span: Span, start: float, end: float, duration: float) -> Spans:
    return resize_region(spans, span, start, end, duration) if span.kind == NOISY else spans


def resize_region(spans: Spans, span: Span, start: float, end: float, duration: float) -> Spans:
    if span.kind not in REGIONS or span not in spans:
        return spans
    rest = tuple(s for s in spans if s != span)
    return paint_region(rest, span.kind, start, end, duration)


def delete(spans: Spans, span: Span) -> Spans:
    return tuple(s for s in spans if s != span)


def span_at(spans: Spans, t: float) -> Optional[Span]:
    hits = [s for s in spans if s.start - _EPS <= t <= s.end + _EPS]
    hits.sort(key=lambda s: (s.kind in REGIONS, abs(s.center - t)))
    return hits[0] if hits else None


def relabel(spans: Spans, span: Span) -> Spans:
    if span.kind not in SOUNDS or span not in spans:
        return spans
    flipped = replace(span, kind=S2 if span.kind == S1 else S1, origin=ORIGIN_HAND)
    return tuple(flipped if s == span else s for s in spans)


def _flip_sounds(spans: Spans, matches: Callable[[Span], bool]) -> Spans:
    return tuple(
        replace(s, kind=S2 if s.kind == S1 else S1, origin=ORIGIN_HAND)
        if s.kind in SOUNDS and matches(s)
        else s
        for s in spans
    )


def flip_after(spans: Spans, t: float) -> Spans:
    return _flip_sounds(spans, lambda s: s.start >= t - _EPS)


def flip_before(spans: Spans, t: float) -> Spans:
    return _flip_sounds(spans, lambda s: s.start < t - _EPS)


def from_states(
    starts: Sequence[float], ends: Sequence[float], states: Sequence[str], origin: str = ORIGIN_ALGORITHM,
    sources: Optional[Sequence[str]] = None,
) -> Spans:
    """Sound spans from an algorithm timeline.

    With *sources*, an S2 placed only by expected timing is left out: nothing was heard there,
    which an Annotation expresses as an S1 followed by another S1.
    """
    srcs = sources if sources is not None else [""] * len(states)
    return from_spans([
        (a, b, s, origin) for a, b, s, src in zip(starts, ends, states, srcs)
        if s in SOUNDS and src != INFERRED_S2
    ])


def from_spans(rows: Iterable[Tuple[float, float, str, str]], clips: Optional[List[dict]] = None) -> Spans:
    raw = sorted((float(a), float(b), k, o) for a, b, k, o in rows if k in KINDS and float(b) > float(a))
    out: List[Span] = []
    for a, b, kind, origin in raw:
        clipped = False
        merged = False
        while out:
            last = out[-1]
            if kind == last.kind and a <= last.end + _EPS:
                out[-1] = replace(last, end=max(last.end, b), clipped=last.clipped or clipped)
                merged = True
                break
            if a >= last.end - _EPS:
                break
            lo, hi = max(a, last.start), min(last.end, b)
            mid = 0.5 * (lo + hi)
            clipped = True
            if clips is not None:
                clips.append({
                    "at": lo, "overlap_sec": hi - lo, "first": last.kind, "second": kind,
                    "first_span": (last.start, last.end), "second_span": (a, b),
                })
            if mid - last.start < _MIN_SPAN:
                out.pop()
                continue
            out[-1] = replace(last, end=mid, clipped=True)
            a = max(a, mid)
            break
        if not merged and b - a >= _MIN_SPAN:
            out.append(Span(kind, a, b, origin, clipped))
    return _normalize(out)


def replace_region(spans: Spans, a: float, b: float, algorithm: Spans) -> Spans:
    a, b = min(a, b), max(a, b)
    kept: List[Span] = []
    for s in spans:
        if not s.overlaps(a, b):
            kept.append(s)
        elif s.kind in REGIONS:
            kept.extend(_cut_region(s, a, b))
    kept.extend(s for s in algorithm if s.kind in SOUNDS and s.start >= a - _EPS and s.end <= b + _EPS)
    return _normalize(kept)


def clip_sounds(spans: Spans, a: float, b: float) -> Spans:
    return _normalize(
        replace(
            s, start=max(a, s.start), end=min(b, s.end),
            clipped=s.clipped or s.start < a or s.end > b,
        )
        for s in spans if s.kind in SOUNDS and s.overlaps(a, b)
    )


def replace_selection(spans: Spans, a: float, b: float, sounds: Spans) -> Spans:
    if not np.isfinite([a, b]).all() or not 0 <= a < b:
        raise ValueError("selection needs finite 0 <= start < end")
    kept: List[Span] = []
    for s in spans:
        if not s.overlaps(a, b):
            kept.append(s)
        else:
            if s.start < a:
                kept.append(replace(s, end=a, clipped=True))
            if s.end > b:
                kept.append(replace(s, start=b, clipped=True))
    result = tuple(sorted([*kept, *clip_sounds(sounds, a, b)], key=lambda s: (s.start, s.end)))
    validate(result)
    return result


def toggle_cut(cuts: Cuts, t: float, duration: float, reach: float = 0.0) -> Cuts:
    """*cuts* without the one nearest to *t*, if it is within *reach* seconds, else with a new one at *t*."""
    nearest = min(cuts, key=lambda c: abs(c - t), default=None)
    if nearest is not None and abs(nearest - t) <= max(reach, _MIN_SPAN):
        return tuple(c for c in cuts if c != nearest)
    t = round(float(t), 3)
    return tuple(sorted((*cuts, t))) if 0.0 < t < duration else cuts


def derived_states(spans: Spans, cuts: Sequence[float] = ()) -> List[Tuple[float, float, str]]:
    gap_name = {(S1, S2): "systole", (S2, S1): "diastole", (S1, S1): "cycle"}
    out: List[Tuple[float, float, str]] = []
    for i, s in enumerate(spans):
        out.append((s.start, s.end, s.kind))
        if i + 1 < len(spans):
            nxt = spans[i + 1]
            name = gap_name.get((s.kind, nxt.kind))
            if name and nxt.start > s.end + _EPS and not spans_cut([s.center, nxt.center], cuts)[0]:
                out.append((s.end, nxt.start, name))
    return out


def bpm_series(
    spans: Spans, min_bpm: float = 25.0, max_bpm: float = 260.0, *, cuts: Sequence[float] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    s1 = np.array([s.center for s in spans if s.kind == S1])
    if len(s1) < 2:
        return np.array([]), np.array([])
    regions = [(s.start, s.end) for s in spans if s.kind in REGIONS]
    a, b = s1[:-1], s1[1:]
    keep = ~spans_cut(s1, cuts)
    if regions:
        ns = np.array(regions)
        first_end_after = np.searchsorted(ns[:, 1], a, side="right")
        has = first_end_after < len(ns)
        keep &= ~(has & (ns[np.minimum(first_end_after, len(ns) - 1), 0] < b))
    d = b - a
    bpm = 60.0 / np.where(d > 0, d, np.nan)
    keep &= np.isfinite(bpm) & (bpm >= min_bpm) & (bpm <= max_bpm)
    return ((a + b) / 2.0)[keep], bpm[keep]


def smooth_series(
    t: np.ndarray, y: np.ndarray, sigma_sec: float, reach: float = 6.0, *, cuts: Sequence[float] = (),
) -> np.ndarray:
    t, y = np.asarray(t, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(cuts) and len(t):
        return np.concatenate([smooth_series(t[p], y[p], sigma_sec, reach) for p in piece_slices(t, cuts)])
    if len(t) == 0 or sigma_sec <= 1e-9:
        return y.copy()
    lo = np.searchsorted(t, t - reach * sigma_sec, side="left")
    hi = np.searchsorted(t, t + reach * sigma_sec, side="right")
    offsets = np.arange(int((hi - lo).max()))
    idx = lo[:, None] + offsets[None, :]
    inside = idx < hi[:, None]
    idx = np.minimum(idx, len(t) - 1)
    w = np.where(inside, np.exp(-0.5 * ((t[idx] - t[:, None]) / sigma_sec) ** 2), 0.0)
    return (w * y[idx]).sum(axis=1) / w.sum(axis=1)


@dataclass(frozen=True)
class Disagreement:
    kind: str  # "missed" | "swapped" | "extra"
    start: float
    end: float
    message: str


def _overlap_ranges(starts: np.ndarray, ends: np.ndarray, a: np.ndarray, b: np.ndarray):
    lo = np.searchsorted(ends, a + _EPS, side="right")
    hi = np.searchsorted(starts, b - _EPS, side="left")
    return lo, np.maximum(hi, lo)


def disagreements(annotation: Spans, algorithm: Spans) -> List[Disagreement]:
    ann = [s for s in annotation if s.kind in SOUNDS]
    alg = [s for s in algorithm if s.kind in SOUNDS]
    noisy = [s for s in annotation if s.kind == NOISY]
    a_start = np.array([s.start for s in ann], dtype=np.float64)
    a_end = np.array([s.end for s in ann], dtype=np.float64)
    g_start = np.array([s.start for s in alg], dtype=np.float64)
    g_end = np.array([s.end for s in alg], dtype=np.float64)
    a_s1 = np.array([s.kind == S1 for s in ann], dtype=bool)
    g_s1 = np.array([s.kind == S1 for s in alg], dtype=bool)

    lo, hi = _overlap_ranges(g_start, g_end, a_start, a_end)
    n_over = hi - lo
    s1_cum = np.concatenate([[0], np.cumsum(g_s1)])
    n_s1 = s1_cum[hi] - s1_cum[lo]
    n_same = np.where(a_s1, n_s1, n_over - n_s1)

    out: List[Disagreement] = []
    for i in np.nonzero(n_over == 0)[0]:
        s = ann[i]
        out.append(Disagreement("missed", s.start, s.end, f"algorithm has no sound at the annotated {s.kind}"))
    for i in np.nonzero((n_over > 0) & (n_same == 0))[0]:
        s = ann[i]
        out.append(Disagreement("swapped", s.start, s.end, f"annotated {s.kind}, algorithm says {alg[lo[i]].kind}"))

    cover = np.zeros(len(alg) + 1, dtype=np.int64)
    np.add.at(cover, lo[n_over > 0], 1)
    np.add.at(cover, hi[n_over > 0], -1)
    matched = np.cumsum(cover[:-1]) > 0
    if noisy:
        n_lo, n_hi = _overlap_ranges(
            np.array([s.start for s in noisy]), np.array([s.end for s in noisy]), g_start, g_end,
        )
        matched |= n_hi > n_lo
    for i in np.nonzero(~matched)[0]:
        s = alg[i]
        out.append(Disagreement("extra", s.start, s.end, f"algorithm {s.kind} where the annotation has none"))
    out.sort(key=lambda d: d.start)
    return out


_FIELDS = ["kind", "start", "end", "origin", "clipped"]


def to_json(ann: Annotation) -> str:
    validate(ann.spans)
    doc = {
        "format": FORMAT_VERSION,
        "fingerprint": ann.fingerprint,
        "duration_sec": round(ann.duration_sec, 6),
        "filename_hint": ann.filename_hint,
        "span_fields": _FIELDS,
        **({"cuts": [round(t, 5) for t in ann.cuts]} if ann.cuts else {}),
        "spans": [[s.kind, round(s.start, 5), round(s.end, 5), s.origin, s.clipped] for s in ann.spans],
    }
    return json.dumps(doc, ensure_ascii=False, indent=1)


def from_json(text: str) -> Annotation:
    doc = json.loads(text)
    if doc.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported Annotation format {doc.get('format')}")
    fields = doc.get("span_fields", _FIELDS)
    spans = tuple(Span(**dict(zip(fields, row))) for row in doc["spans"])
    validate(spans)
    return Annotation(doc["fingerprint"], float(doc["duration_sec"]), doc.get("filename_hint", ""), spans, _cuts_of(doc))


def _cuts_of(doc: dict) -> Cuts:
    cuts = tuple(sorted(float(t) for t in doc.get("cuts", ())))
    if not all(np.isfinite(cuts)):
        raise ValueError("invalid cut time")
    return cuts


def save(ann: Annotation, path: os.PathLike | str) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(to_json(ann), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load(path: os.PathLike | str) -> Annotation:
    return from_json(Path(path).read_text(encoding="utf-8"))


def sidecar_path(recording_path: os.PathLike | str) -> Path:
    p = Path(recording_path)
    return p.with_name(p.stem + SUFFIX)


def renamed_sidecars(old: os.PathLike | str, new: os.PathLike | str) -> List[Tuple[Path, Path]]:
    """(name now, name after) of the label files a Recording renamed from *old* to *new* may have.

    The first that exists is its own: ``rec.flac.annotation.json`` means another Recording has the default name.
    """
    old, new = Path(old), Path(new)
    return [(old.with_name(old.name + SUFFIX), new.with_name(new.name + SUFFIX)),
            (sidecar_path(old), sidecar_path(new))]


def fingerprint_in(path: os.PathLike | str) -> Optional[str]:
    """Fingerprint of the Recording an Annotation file belongs to, or None if it cannot be read."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc.get("fingerprint") if isinstance(doc, dict) else None


def new_sidecar_path(recording_path: os.PathLike | str, fingerprint: str) -> Path:
    """Where to save a Recording's Annotation without replacing another Recording's file.

    ``rec.wav`` and ``rec.flac`` share the default name; the second one saved becomes
    ``rec.flac.annotation.json``, which is still found by its fingerprint.
    """
    p = Path(recording_path)
    names = [p.stem, p.name] + [f"{p.name} ({i})" for i in range(2, 1000)]
    for name in names:
        path = p.with_name(name + SUFFIX)
        if not path.exists() or fingerprint_in(path) == fingerprint:
            return path
    raise FileExistsError(f"no free Annotation filename for {p.name}")


def find_for_recording(recording_path: os.PathLike | str, fingerprint: str) -> Optional[Path]:
    preferred = sidecar_path(recording_path)
    candidates = [preferred] + sorted(p for p in Path(recording_path).parent.glob(f"*{SUFFIX}") if p != preferred)
    for p in candidates:
        if p.is_file() and fingerprint_in(p) == fingerprint:
            return p
    return None


def cuts_for_recording(recording_path: os.PathLike | str, fingerprint: str) -> Cuts:
    """The cuts marked in the Annotation beside a Recording; none if it has no Annotation."""
    found = find_for_recording(recording_path, fingerprint)
    return _cuts_of(json.loads(found.read_text(encoding="utf-8"))) if found else ()
