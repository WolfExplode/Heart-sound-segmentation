"""Reading SensSmartTech recordings and keeping its final-test people apart."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarking import senssmarttech as sst


def _write(folder, name: str, columns: np.ndarray) -> None:
    n = columns.shape[1]
    columns.astype("<i4").tofile(folder / f"{name}.dat")
    rows = "".join(f"{name}.dat 32 100.0(0)/mV 32 0 0 0 0 x{i}\n" for i in range(n))
    (folder / f"{name}.hea").write_text(f"{name} {n} 1000 {len(columns)}\n{rows}", encoding="utf-8")


def _recording(root, name: str, beats: np.ndarray) -> None:
    folder = root / "WFDB"
    folder.mkdir(exist_ok=True)
    t = np.arange(30_000) / 1000
    noise = np.random.default_rng(0).normal(0.0, 1.0, (len(t), 4))
    qrs = np.exp(-0.5 * ((t[:, None] - beats[None, :]) / 0.012) ** 2).sum(axis=1)
    leads = 40.0 * noise
    leads[:, 2] += 5000.0 * qrs  # only one lead shows the heart
    _write(folder, f"{name}_ecg", leads)
    _write(folder, f"{name}_pcg", (1_000_000 + 400 * np.sin(2 * np.pi * 50 * t))[:, None])


def test_reads_the_lead_that_shows_the_heart(tmp_path):
    beats = np.arange(1.0, 29.0, 0.6)
    _recording(tmp_path, "1_10-00-00", beats)
    (record,) = sst.cohort_records(tmp_path, "development")
    ref, sig = sst.read_record(record)
    assert (record.name, record.subject) == ("1_10-00-00", 1)
    assert len(ref.r_peaks) >= 0.95 * len(beats)
    assert np.abs(ref.r_peaks[:, None] - beats[None, :]).min(axis=1).max() < 0.03
    assert sig.sample_rate == 1000 and np.abs(sig.samples).max() == pytest.approx(1.0)
    assert abs(float(sig.samples.mean())) < 0.01  # the stored offset is gone


def test_everyone_is_on_one_side(tmp_path):
    for person in range(1, 33):
        header = tmp_path / "WFDB" / f"{person}_10-00-00_pcg.hea"
        header.parent.mkdir(exist_ok=True)
        header.touch()
    dev, test = ({r.subject for r in sst.cohort_records(tmp_path, side)} for side in ("development", "test"))
    assert len(dev) == len(test) == 16 and not dev & test
    with pytest.raises(ValueError):
        sst.cohort_records(tmp_path, "everyone")


def test_unexpected_format_is_refused(tmp_path):
    _recording(tmp_path, "1_10-00-00", np.arange(1.0, 29.0, 0.6))
    header = tmp_path / "WFDB" / "1_10-00-00_pcg.hea"
    header.write_text(header.read_text(encoding="utf-8").replace(".dat 32 ", ".dat 16 "), encoding="utf-8")
    with pytest.raises(ValueError, match="32-bit"):
        sst.read_record(sst.cohort_records(tmp_path, "development")[0])
