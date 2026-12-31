"""Export of chosen stems, from the dialog's choices to the files."""
from pathlib import Path
import time

import numpy as np
from PySide6 import QtCore, QtWidgets
import pytest
import soundfile as sf

from pcg import stems
from pcg.annotation import Span
from pcg.app.export_dialog import ExportDialog
from pcg.app.state import Settings
from pcg.app.workspace import Workspace

SR = 4000
SPANS = tuple(Span(k, t + d, t + d + 0.1) for t in np.arange(0.5, 9, 0.8) for k, d in (("S1", 0.0), ("S2", 0.3)))


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "rec.wav"
    sf.write(path, 0.1 * np.random.default_rng(0).normal(size=SR * 10), SR, subtype="FLOAT")
    return path


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr("pcg.app.export_dialog.downloads_dir", lambda: tmp_path)
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    d = ExportDialog(None, settings, "rec", has_annotation=False, has_region=False)
    d.cards["stems"].setChecked(True)
    yield d
    d.close()


def test_dialog_names_one_file_each_or_one_mix(dialog, tmp_path):
    dialog._export()
    assert dialog.stem_files == {tmp_path / f"rec_{n}.wav": (n,) for n in stems.STEMS}
    dialog.stem_boxes["rest"].setChecked(False)
    dialog.stem_layout.set_value("mix")
    dialog._stems_changed()
    dialog._export()
    assert dialog.stem_files == {tmp_path / "rec_S1+S2.wav": ("S1", "S2")}
    again = ExportDialog(None, dialog.settings, "other", has_annotation=False, has_region=False)
    assert again.fmt == "stems" and again._chosen_stems() == ("S1", "S2") and again.name.text() == "other_S1+S2"


def test_dialog_needs_a_sound_and_asks_before_replacing(dialog, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: said.append(a[2]))
    for box in dialog.stem_boxes.values():
        box.setChecked(False)
    dialog._export()
    assert said and not dialog.path
    dialog.stem_boxes["rest"].setChecked(True)
    (tmp_path / "rec_rest.wav").write_bytes(b"old")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a: said.append(a[2]) or QtWidgets.QMessageBox.StandardButton.No)
    dialog._export()
    assert "rec_rest.wav" in said[-1] and not dialog.path


def test_files_hold_the_chosen_stems_and_range(recording, tmp_path):
    x = sf.read(recording)[0]
    whole = stems.separate(x, SR, SPANS)
    files = {tmp_path / "rest.wav": ("rest",), tmp_path / "beats.wav": ("S1", "S2")}
    stems.write_wavs(recording, "mixed", SPANS, (), files, 2.0, 5.0)
    np.testing.assert_allclose(sf.read(tmp_path / "rest.wav")[0], whole["rest"][2 * SR : 5 * SR], atol=1e-6)
    both = whole["S1"] + whole["S2"]
    np.testing.assert_allclose(sf.read(tmp_path / "beats.wav")[0], both[2 * SR : 5 * SR], atol=1e-6)
    assert not list(tmp_path.glob("*.part"))


def test_a_mix_is_filled_only_where_a_sound_is_left_out(recording, tmp_path):
    x = sf.read(recording)[0]
    parts = stems.split(x, SR, SPANS)
    files = {tmp_path / "all.wav": stems.STEMS, tmp_path / "no_s2.wav": ("S1", "rest")}
    stems.write_wavs(recording, "mixed", SPANS, (), files)
    np.testing.assert_allclose(sf.read(tmp_path / "all.wav")[0], x, atol=1e-6)
    np.testing.assert_allclose(
        sf.read(tmp_path / "no_s2.wav")[0], x - parts.sounds["S2"] + parts.filling["S2"], atol=1e-6)


@pytest.mark.parametrize("name, spans, start", [("rec.wav", SPANS, 0), ("a.wav", (), 0), ("a.wav", SPANS, 99)])
def test_bad_requests_write_nothing(recording, tmp_path, name, spans, start):
    before = recording.read_bytes()
    with pytest.raises(ValueError):
        stems.write_wavs(recording, "mixed", spans, (), {tmp_path / name: ("S1",)}, start)
    assert recording.read_bytes() == before and sorted(p.name for p in tmp_path.glob("*.wav")) == ["rec.wav"]


def test_workspace_exports_in_the_background(recording, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pcg.analysis import Library

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    shown, failed = [], []
    monkeypatch.setattr("pcg.app.workspace.reveal_in_folder", shown.append)
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a: failed.append(a[2]))
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ws.ini"), QtCore.QSettings.Format.IniFormat)
    ws = Workspace(settings, Library(tmp_path / "library"))
    ws.path, ws.algo_spans, ws.analysis = str(recording), SPANS, SimpleNamespace(channel="mixed", cuts=())

    def export(name):
        ws._export_stems({Path(tmp_path / name): ("rest",)}, {"source": "analysis", "range": "whole"}, True)
        end = time.monotonic() + 20
        while ws.status.text().startswith("Exporting") and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    export("out.wav")
    assert shown == [str(tmp_path / "out.wav")] and len(sf.read(shown[0])[0]) == SR * 10 and not failed
    export("rec.wav")
    assert "cannot be replaced" in failed[0]
    ws.analysis = None
    ws.close()
