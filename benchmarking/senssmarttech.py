"""SensSmartTech: 30-second heart sound recordings of healthy adults, made together with an ECG before and after exercise.

Nothing here is used in training. The ECG gives the reference, as for EPHNOGRAM (``ephnogram.py``).
``DEVELOPMENT_PEOPLE``, a random half, are always scored; the others only on request.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.signal import resample_poly

from benchmarking.ephnogram import ECG_RATE, EcgReference, ecg_reference
from pcg.engine import AudioSignal

RATE = 1000
ECG_LEADS = 4
DEVELOPMENT_PEOPLE = frozenset({1, 3, 4, 5, 7, 9, 11, 12, 17, 19, 22, 24, 26, 27, 30, 31})
S1_DELAY_SEC = 0.07  # typical time from the R wave to the middle of S1; longer than in EPHNOGRAM


@dataclass(frozen=True)
class Record:
    name: str
    subject: int
    header: Path  # of the heart sound; the ECG is beside it


def cohort_records(root: Path, side: str) -> List[Record]:
    """Records of the people on one *side* of the split: ``development`` or ``test``."""
    if side not in ("development", "test"):
        raise ValueError(f"unknown side {side!r}")
    out = []
    for header in sorted((root / "WFDB").glob("*_pcg.hea")):
        name = header.stem.removesuffix("_pcg")
        subject = int(name.split("_")[0])
        if (subject in DEVELOPMENT_PEOPLE) == (side == "development"):
            out.append(Record(name, subject, header))
    return out


def _samples(header: Path, channels: int) -> np.ndarray:
    lines = header.read_text(encoding="utf-8").splitlines()
    _, n_channels, rate, *_ = lines[0].split()
    if int(n_channels) != channels or int(float(rate)) != RATE or any(x.split()[1] != "32" for x in lines[1 : channels + 1]):
        raise ValueError(f"{header.name}: expected {channels} 32-bit channels at {RATE} Hz")
    return np.fromfile(header.with_suffix(".dat"), dtype="<i4").reshape(-1, channels).astype(np.float64)


def read_record(record: Record) -> Tuple[EcgReference, AudioSignal]:
    """The R waves from whichever ECG lead shows the most, and the heart sound."""
    ecg = _samples(record.header.with_name(f"{record.name}_ecg.hea"), ECG_LEADS)
    references = [ecg_reference(resample_poly(lead, 1, RATE // ECG_RATE)) for lead in ecg.T]
    pcg = _samples(record.header, 1)[:, 0]
    pcg -= np.median(pcg)  # stored with a large offset
    pcg /= max(1.0, float(np.abs(pcg).max()))
    return max(references, key=lambda r: len(r.r_peaks)), AudioSignal(pcg.astype(np.float32), RATE)
