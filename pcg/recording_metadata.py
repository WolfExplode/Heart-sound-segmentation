"""Recording metadata sidecars in the analysis library, keyed by audio identity."""
from __future__ import annotations

import json
import os
from pathlib import Path

from pcg.trend import TRENDS, Marks, TrendMark


def metadata_path(library_root, fingerprint: str) -> Path:
    if not fingerprint or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in fingerprint
    ):
        raise ValueError("Invalid recording fingerprint")
    return Path(library_root) / f"{fingerprint}.recording.json"


def load(library_root, fingerprint: str) -> dict:
    path = metadata_path(library_root, fingerprint)
    if not path.exists():
        return {"version": 1, "person": {}, "recoveries": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("person"), dict)
        or not isinstance(data.get("recoveries"), dict)
        or any(not isinstance(value, dict) for value in data.get("recoveries", {}).values())
    ):
        raise ValueError("Unsupported recording metadata format")
    try:
        trend_marks(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Unsupported recording metadata format") from exc
    return data


def trend_marks(data: dict) -> Marks:
    """Rises, falls, plateaus and level stretches marked by hand."""
    marks = tuple(TrendMark(float(m["start"]), float(m["end"]), m["trend"]) for m in data.get("trend", []))
    if any(m.trend not in TRENDS or not m.start < m.end for m in marks):
        raise ValueError("invalid trend mark")
    return marks


def set_trend_marks(data: dict, marks: Marks) -> None:
    data["trend"] = [{"start": m.start, "end": m.end, "trend": m.trend} for m in marks]


def save(library_root, fingerprint: str, data: dict) -> None:
    path = metadata_path(library_root, fingerprint)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
