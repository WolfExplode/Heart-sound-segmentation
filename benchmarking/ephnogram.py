"""EPHNOGRAM: heart sounds recorded together with an ECG, at rest and during exercise.

The ECG gives a reference that never looks at the sound: S1 follows each R wave closely and S2 comes
much later, so S1/S2 swaps show up without hand labels. Only stretches where two different R-wave
detectors agree and the rhythm is steady are scored. S2 has no reference here.

``ephnogram_split.json`` divides the people, not the recordings, into a development half for tuning
and a test half that is scored only on request.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from pcg.engine import AudioSignal

SPLIT_FILE = Path(__file__).with_name("ephnogram_split.json")
# Byte-for-byte copies of 0031 and 0069, listed under another person's ID.
DUPLICATES = ("ECGPCG0001", "ECGPCG0002")
ECG_RATE = 500
S1_DELAY_SEC = 0.04  # typical time from the R wave to the middle of S1
Window = Tuple[float, float]


@dataclass(frozen=True)
class Record:
    name: str
    subject: str
    activity: str
    ecg_notes: str
    pcg_notes: str
    header: Path


@dataclass(frozen=True)
class EcgReference:
    r_peaks: np.ndarray  # seconds; only beats inside *windows*
    windows: List[Window]  # stretches from one trusted R wave to another


def load_records(root: Path) -> List[Record]:
    out = []
    with (root / "ECGPCGSpreadsheet.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row["Record Name"] or "").strip()
            header = root / "WFDB" / f"{name}.hea"
            if name and header.is_file():
                out.append(Record(
                    name, row["Subject ID"].strip(), row["Recording Scenario"].strip(),
                    row["ECG Notes"].strip(), row["PCG Notes"].strip(), header,
                ))
    return out


def has_heart_sound(record: Record) -> bool:
    """False where the dataset's authors report no usable heart sound at all."""
    return record.pcg_notes.lower() not in ("noise", "disconnected")


def cohort_records(root: Path, side: str) -> List[Record]:
    """Records of the people on one *side* of the split: ``development`` or ``test``."""
    split: Dict[str, List[str]] = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    people = set(split[side])
    return [r for r in load_records(root)
            if r.subject in people and r.name not in DUPLICATES and has_heart_sound(r)]


def read_record(header: Path) -> Tuple[np.ndarray, AudioSignal]:
    """Return the ECG at ``ECG_RATE`` (mV) and the PCG as an ``AudioSignal``."""
    lines = [x for x in header.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    _, n_channels, rate, *_ = lines[0].split()
    channels, sr = int(n_channels), int(float(rate))
    signals = [x.split() for x in lines[1 : channels + 1]]
    names = [x[-1] for x in signals]
    if any(x[1] != "16" for x in signals) or len({x[0] for x in signals}) != 1:
        raise ValueError(f"{header.name}: expected one 16-bit data file")
    raw = np.memmap(header.with_name(signals[0][0]), dtype="<i2", mode="r").reshape(-1, channels)

    ecg_i, pcg_i = names.index("ECG"), names.index("PCG")
    match = re.match(r"([-\d.eE+]+)\((-?\d+)\)", signals[ecg_i][2])
    if match is None:
        raise ValueError(f"{header.name}: unreadable ECG gain {signals[ecg_i][2]!r}")
    ecg = (raw[:, ecg_i].astype(np.float64) - float(match[2])) / float(match[1])
    if sr % ECG_RATE:
        raise ValueError(f"{header.name}: unsupported sample rate {sr}")
    pcg = raw[:, pcg_i].astype(np.float32) / 32768.0
    return resample_poly(ecg, 1, sr // ECG_RATE), AudioSignal(pcg, sr)


def _band(x: np.ndarray, low: float, high: float) -> np.ndarray:
    return sosfiltfilt(butter(2, [low, high], btype="band", fs=ECG_RATE, output="sos"), x)


def _pick(strength: np.ndarray) -> np.ndarray:
    """Peaks at least 40% as strong as the usual strongest peak nearby."""
    usual = median_filter(maximum_filter1d(strength, 2 * ECG_RATE)[:: ECG_RATE // 5], size=51, mode="nearest")
    usual = np.repeat(usual, ECG_RATE // 5)[: len(strength)]
    return find_peaks(strength, height=np.maximum(0.4 * usual, 1e-12), distance=int(0.24 * ECG_RATE))[0]


def ecg_reference(ecg: np.ndarray, *, agree_sec: float = 0.05, min_window_sec: float = 10.0) -> EcgReference:
    """R waves in the stretches where both detectors agree on every beat and the rhythm is steady."""
    if len(ecg) < 2 * ECG_RATE:
        return EcgReference(np.empty(0), [])
    # One detector follows the slope of the QRS, the other its high-frequency content, which T waves lack.
    slope = np.sqrt(uniform_filter1d(np.gradient(_band(ecg, 8.0, 20.0)) ** 2, int(0.08 * ECG_RATE)))
    sharp = uniform_filter1d(np.abs(_band(ecg, 18.0, 40.0)), int(0.06 * ECG_RATE))
    a, b = _pick(slope) / ECG_RATE, _pick(sharp) / ECG_RATE
    if len(a) < 3 or len(b) < 3:
        return EcgReference(np.empty(0), [])

    def nearest(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        j = np.clip(np.searchsorted(y, x), 1, len(y) - 1)
        return np.minimum(np.abs(x - y[j - 1]), np.abs(x - y[j]))

    agreed = nearest(a, b) <= agree_sec
    lonely_b = b[nearest(b, a) > agree_sec]
    rr = np.diff(a)
    usual_rr = median_filter(rr, size=9, mode="mirror")  # "nearest" would compare the first interval with itself
    good = agreed[:-1] & agreed[1:] & (rr >= 0.27) & (rr <= 2.0) & (np.abs(rr - usual_rr) <= 0.2 * usual_rr)
    good &= np.searchsorted(lonely_b, a[1:]) == np.searchsorted(lonely_b, a[:-1])

    edges = np.diff(np.r_[0, good.astype(np.int8), 0])
    beats, windows = [], []
    for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if a[j] - a[i] >= min_window_sec:
            windows.append((float(a[i]), float(a[j])))
            beats.append(a[i : j + 1])
    return EcgReference(np.concatenate(beats) if beats else np.empty(0), windows)


def _windowed_beats(ref: EcgReference) -> List[np.ndarray]:
    return [ref.r_peaks[(ref.r_peaks >= a) & (ref.r_peaks <= b)] for a, b in ref.windows]


def sound_spans(
    ref: EcgReference, envelope: np.ndarray, rate: int, *, beats: int = 31, sound_sec: float = 0.10,
) -> List[Tuple[float, float, str]]:
    """Training labels: S1, systole, S2 and diastole spans placed from the ECG.

    How long after the R wave each sound comes is read off the median envelope of the surrounding
    beats. Footsteps and other noise are not in step with the heart, so they drop out of that median.
    No detector output is used. A cycle whose S2 does not stand out is labelled up to its S1 only,
    with the rest marked ``unknown``.
    """
    lags = np.arange(-int(0.05 * rate), int(0.50 * rate))
    lag_sec = lags / rate
    out: List[Tuple[float, float, str]] = []
    half = 0.5 * sound_sec
    for r in _windowed_beats(ref):
        n = len(r)
        idx = np.clip(np.rint(r * rate).astype(int)[:, None] + lags, 0, len(envelope) - 1)
        cycles = envelope[idx]
        cycles = cycles / np.maximum(np.median(cycles, axis=1, keepdims=True), 1e-9)
        rr = np.diff(r)
        s1, s2 = np.empty(n), np.full(n, np.nan)
        for i in range(n):
            lo = int(np.clip(i - beats // 2, 0, max(0, n - beats)))
            typical = np.median(cycles[lo : lo + beats], axis=0)
            period = float(np.median(rr[lo : lo + beats]))
            near = (lag_sec >= -0.02) & (lag_sec <= 0.12)
            s1[i] = lag_sec[near][np.argmax(typical[near])]
            # Systole shortens with heart rate but far less than the whole cycle does.
            expected = s1[i] + 0.32 - 0.00126 * (60.0 / period - 60.0)
            late = (lag_sec >= expected - 0.09) & (lag_sec <= min(expected + 0.08, period - 0.12))
            if late.sum() > 3:
                k = int(np.argmax(typical[late]))
                stands_out = typical[late][k] > 1.3 * np.percentile(typical[lag_sec > s1[i] + 0.06], 25)
                if stands_out and 0 < k < late.sum() - 1:
                    s2[i] = lag_sec[late][k] + 0.01  # the envelope peaks a little before the middle of S2
        for i in range(n - 1):
            a, b, end = r[i] + s1[i] - half, r[i] + s1[i] + half, r[i + 1] + s1[i + 1] - half
            out.append((a, b, "S1"))
            if np.isfinite(s2[i]) and r[i] + s2[i] + half < end:
                c, d = max(b, r[i] + s2[i] - half), r[i] + s2[i] + half
                out.extend([(b, c, "systole"), (c, d, "S2"), (d, end, "diastole")])
            else:
                out.append((b, end, "unknown"))
        out.append((r[-1] + s1[-1] - half, r[-1] + s1[-1] + half, "S1"))
    return [x for x in out if x[1] > x[0]]
