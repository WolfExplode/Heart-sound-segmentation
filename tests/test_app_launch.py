"""Files opened from the CLI remain visible in Run, including Workspace analyses."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PySide6 import QtCore, QtTest, QtWidgets
from shiboken6 import isValid

from pcg import analysis, annotation as an
from pcg.app import main, state
from pcg.app.run_screen import RunScreen


@pytest.fixture
def app_setup(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(state.Settings, "__init__", lambda self: setattr(
        self, "q", QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)))
    monkeypatch.setattr(RunScreen, "_check_status", lambda self, paths: None)
    return app


@pytest.mark.parametrize("analyze", [False, True])
def test_single_file_launch_populates_run_and_uses_one_worker(app_setup, tmp_path, monkeypatch, analyze):
    path = tmp_path / "recording.wav"
    sf.write(str(path), np.zeros(400), 4000)
    calls = []
    windows = []
    real_window = main.MainWindow

    def make_window(library):
        win = real_window(library)
        windows.append(win)
        return win

    def start_process(worker, args):
        calls.append(args)
        worker.test_running = True

    monkeypatch.setattr(main, "MainWindow", make_window)
    monkeypatch.setattr(state.AnalyzeWorker, "_start_process", start_process)
    monkeypatch.setattr(state.AnalyzeWorker, "running", property(lambda self: getattr(self, "test_running", False)))
    monkeypatch.setattr(main.Workspace, "_load_audio", lambda self: None)

    def exec_app(self):
        win = windows[0]
        run = win.run_screen
        # A first open identifies the recording off the UI thread; the run starts once it has.
        deadline = QtCore.QDeadlineTimer(10000)
        while not win.workspace.fingerprint and not deadline.hasExpired():
            app_setup.processEvents()
        assert win.tabs.currentWidget() is win.workspace
        assert [r.path for r in run.rows] == [str(path)]
        assert run.rows[0].status == "starting…"
        assert run.workers[str(path)] is win.workspace.worker
        assert len(calls) == 1  # Opening starts analysis; --analyze must not duplicate it.
        win.workspace.worker.progress.emit("Detecting S1 & S2 cardiac cycles...")
        assert run.rows[0].status == "Detecting S1 & S2 cardiac cycles..."
        assert "Detecting S1 & S2 cardiac cycles..." in run.console.toPlainText()
        return 0

    monkeypatch.setattr(QtWidgets.QApplication, "exec", exec_app)
    try:
        assert main.main([str(path)], library=str(tmp_path / "library"), analyze=analyze) == 0
    finally:
        for win in windows:
            win.run_screen.workers.clear()
            win.workspace.worker.test_running = False
            win.workspace.shutdown()
            win.close()
        app_setup.processEvents()


def test_first_launch_is_maximized_before_the_recording_opens(app_setup, tmp_path, monkeypatch):
    path = tmp_path / "recording.wav"
    path.touch()
    opened, windows = [], []

    def open_in_workspace(win, path):
        windows.append(win)
        opened.append((win.isMaximized(), win.frameGeometry().size(), win.screen().availableGeometry().size()))

    monkeypatch.setattr(main.MainWindow, "open_in_workspace", open_in_workspace)
    monkeypatch.setattr(QtWidgets.QApplication, "exec", lambda self: 0)
    try:
        assert main.main([str(path)], library=str(tmp_path / "library")) == 0
        maximized, size, available = opened[0]
        assert maximized
        assert size.width() == available.width()
    finally:
        for win in windows:
            win.close()
        app_setup.processEvents()


@pytest.mark.parametrize("error,status", [("", "done"), ("decoder failed", "failed"), ("cancelled", "cancelled")])
def test_workspace_worker_reports_result_and_can_be_reused(app_setup, tmp_path, monkeypatch, error, status):
    run = RunScreen(state.Settings(), analysis.Library(tmp_path / "library"))
    owner = QtCore.QObject()
    worker = state.AnalyzeWorker(owner)
    run.watch_workspace_worker(worker)
    path = str(tmp_path / "recording.wav")
    bpm = {"start_bpm": 100, "min_bpm": 90, "max_bpm": 110}
    monkeypatch.setattr(analysis, "load", lambda path: SimpleNamespace(summary={"bpm": bpm}))
    try:
        worker.started.emit(path)
        worker.log.emit("WARNING root: example warning")
        assert "example warning" in run.console.toPlainText()
        worker.finished.emit([] if error else ["saved.analysis.zip"], error)
        assert run.rows[0].status == status
        assert not run.busy()
        if not error:
            assert run.rows[0].bpm == bpm
            assert run.rows[0].analyses == ["saved.analysis.zip"]
            assert "100, 90–110 BPM" in run.rows[0].result
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        assert isValid(worker)  # Workspace owns this worker and needs it for Ctrl+R.
        worker.started.emit(path)
        assert len(run.rows) == 1
        assert run.busy()
        assert not run.rows[0].log
        assert run.rows[0].status == "starting…"
    finally:
        run.workers.clear()
        run.close()


@pytest.mark.parametrize("recording,error,refresh", [
    ("recording.wav", "", True),
    ("other.wav", "", False),
    ("recording.wav", "decoder failed", False),
    ("recording.wav", "cancelled", False),
])
def test_run_completion_refreshes_only_matching_workspace(app_setup, tmp_path, monkeypatch,
                                                        recording, error, refresh):
    win = main.MainWindow(analysis.Library(tmp_path / "library"))
    ws = win.workspace
    ws.path = str(tmp_path / "recording.wav")
    ws._set_doc(state.AnnotationDoc(an.Annotation("fp", 10, "recording.wav", (
        an.Span("S1", 1, 1.1),)), None, draft=False))
    ws.doc.apply(lambda spans: spans + (an.Span("S2", 2, 2.1),))
    doc, spans = ws.doc, ws.doc.spans
    old = SimpleNamespace(channel="right")
    ws.analysis = old
    ws.region = (2, 4)
    ws.selected = spans[0]
    ws.lanes["states"].plot.setXRange(2, 4, padding=0)
    view = ws.lanes["states"].plot.getViewBox().viewRange()[0]
    new = SimpleNamespace(
        channel="right", duration_sec=10,
        states=SimpleNamespace(start=np.array([3.0]), end=np.array([3.1]), state=["S1"], source=[""]),
        summary={"bpm": {"start_bpm": 100, "min_bpm": 90, "max_bpm": 110}},
    )
    opened, updated = [], []

    def open_analysis(path):
        opened.append(path)
        return new

    monkeypatch.setattr(win.library, "open", open_analysis)
    monkeypatch.setattr(analysis, "load", lambda path: new)
    for method in ("_rebuild_plots", "_update_header", "_on_doc_changed"):
        monkeypatch.setattr(ws, method, lambda method=method: updated.append(method))
    monkeypatch.setattr(ws, "_load_audio", lambda: None)
    run_path = str(tmp_path / recording)
    paths = ["new-left.analysis.zip", "new-right.analysis.zip"]
    win.run_screen.add_paths([run_path])
    try:
        win.run_screen._finished(run_path, [] if error else paths, error)
        assert ws.analysis is (new if refresh else old)
        assert opened == ([paths[1]] if refresh else [])
        assert updated == (["_rebuild_plots", "_update_header", "_on_doc_changed"] if refresh else [])
        assert ws.doc is doc and ws.doc.spans == spans and ws.doc.dirty
        assert ws.selected == spans[0] and ws.region == (2, 4)
        np.testing.assert_allclose(ws.lanes["states"].plot.getViewBox().viewRange()[0], view)
        assert win.tabs.currentWidget() is win.run_screen
        if refresh:
            assert ws.algo_spans[0].start == 3.0
    finally:
        ws.doc = None  # Avoid an unsaved-Annotation prompt during teardown.
        win.close()
        app_setup.processEvents()


@pytest.mark.parametrize("locked", [False, True])
def test_rename_releases_the_video_and_workspace_follows(app_setup, tmp_path, monkeypatch, locked):
    path = tmp_path / "recording.wav"
    path.write_bytes(b"")
    win = main.MainWindow(analysis.Library(tmp_path / "library"))
    ws, run = win.workspace, win.run_screen
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *args: messages.append(args[-1]))
    try:
        run.add_paths([str(path)])
        run.rows[0].bpm = {"start_bpm": 101, "min_bpm": 70, "max_bpm": 141}
        ws.path = str(path)
        labels = an.sidecar_path(path)
        ann = an.Annotation("fp", 1.0, path.name, ())
        an.save(ann, labels)
        ws._set_doc(state.AnnotationDoc(ann, labels, draft=False))
        shown = []
        monkeypatch.setattr(ws.video_window, "set_recording", shown.append)
        monkeypatch.setattr(ws.video_btn, "isChecked", lambda: True)
        real = os.rename

        def rename(src, dst):
            assert shown == [None]  # let go before the rename
            if locked:
                raise PermissionError(13, "in use")
            real(src, dst)

        monkeypatch.setattr("pcg.batch.os.rename", rename)
        monkeypatch.setattr("pcg.embed.embed", lambda path, lib: (True, ""))
        run.save_bpm()
        while run.busy():
            app_setup.processEvents()
        now = path if locked else tmp_path / "recording [101,70-141bpm].wav"
        assert now.exists() and run.rows[0].path == ws.path == str(now)
        assert shown == [None, str(now)]
        assert ws.doc.path == an.sidecar_path(now) and ws.doc.path.exists()
        assert bool(messages) == locked
    finally:
        monkeypatch.undo()
        ws.shutdown()
        win.close()
        app_setup.processEvents()


def test_emoji_buttons_toggle_the_selected_filenames(app_setup, tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("a 🏃.wav", "b.wav", "c.wav")]
    for p in paths:
        p.write_bytes(b"")
    an.save(an.Annotation("fp", 1.0, "b.wav", ()), an.sidecar_path(paths[1]))
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *args: messages.append(args[-1]))
    win = main.MainWindow(analysis.Library(tmp_path / "library"))
    run = win.run_screen
    names = lambda: sorted(p.name for p in tmp_path.glob("*.wav"))
    try:
        run.add_paths([str(p) for p in paths])
        button = run.tags.buttons["🏃"]
        button.click()  # nothing selected
        assert not button.isChecked() and "b.wav" in names()
        run.table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 1, run.table.columnCount() - 1), True)
        assert not button.isChecked()  # only one of the two has it
        button.click()
        assert names() == ["a 🏃.wav", "b 🏃.wav", "c.wav"] and button.isChecked()
        assert (tmp_path / "b 🏃.annotation.json").exists()
        button.click()
        assert names() == ["a.wav", "b.wav", "c.wav"] and not button.isChecked()
        assert an.sidecar_path(paths[1]).exists()
        run.workers[run.rows[0].path] = None
        button.click()
        assert names() == ["a.wav", "b 🏃.wav", "c.wav"] and "being analysed" in messages[0]
    finally:
        run.workers.clear()
        win.workspace.shutdown()
        win.close()
        app_setup.processEvents()


def test_tag_buttons_can_be_added_and_deleted(app_setup, tmp_path):
    lib = analysis.Library(tmp_path / "library")
    win = main.MainWindow(lib)
    tags = win.run_screen.tags
    typed = "abcdefghijklmnopqrstuvwxyz 0123456789 & R"
    try:
        win.show()
        tags.plus.click()
        assert not tags.field.isHidden()
        QtTest.QTest.keyClicks(tags.field, typed)  # the Workspace's letter shortcuts must not take any
        assert tags.field.text() == typed
        QtTest.QTest.keyClick(tags.field, QtCore.Qt.Key.Key_Return)
        assert tags.field.isHidden() and list(tags.buttons)[-1] == typed
        for bad in ("a/b", "  ", typed):  # not a filename, empty, already there
            tags.field.show()
            tags.field.setText(bad)
            tags.field.returnPressed.emit()
            assert not tags.field.isHidden() and len(tags.buttons) == 5
        win.activateWindow()
        tags.field.setFocus()
        app_setup.processEvents()
        QtTest.QTest.keyClick(tags.field, QtCore.Qt.Key.Key_Escape)
        assert tags.field.isHidden()
        tags.menu("⭐").actions()[0].trigger()
        want = ["🏃", "💦", "🌟", typed]
        assert list(tags.buttons) == want
        assert RunScreen(state.Settings(), lib).tags.settings.filename_tags == want  # remembered
        for tag in want:
            tags.delete(tag)
        assert not RunScreen(state.Settings(), lib).tags.buttons  # deleting all does not bring the defaults back
    finally:
        win.workspace.shutdown()
        win.close()
        app_setup.processEvents()


def test_tags_get_their_own_line_only_when_the_toolbar_is_full(app_setup, tmp_path):
    run = RunScreen(state.Settings(), analysis.Library(tmp_path / "library"))
    inline = lambda: run._bar.indexOf(run.tags) >= 0

    def settle():
        for _ in range(5):
            app_setup.processEvents()

    try:
        run.resize(2400, 700)  # the offscreen fallback font is wide
        run.show()
        settle()
        assert inline()
        run.settings.filename_tags = [f"tag number {i}" for i in range(40)]
        run.tags._rebuild()
        settle()
        assert not inline()
        inside = run.tags.rect()
        assert all(inside.contains(w.geometry()) for w in (*run.tags.buttons.values(), run.tags.plus))
        for tag in list(run.tags.buttons)[2:]:
            run.tags.delete(tag)
        settle()
        assert inline()
    finally:
        run.close()
        app_setup.processEvents()


@pytest.mark.parametrize("width", [1600, 420])  # one line, and wrapped onto several
def test_tag_buttons_are_reordered_by_dragging(app_setup, tmp_path, width):
    run = RunScreen(state.Settings(), analysis.Library(tmp_path / "library"))
    tags = run.tags
    tags.setParent(None)
    names = ["🏃", "a much longer tag", "⭐", "another long tag", "c", "d"]
    run.settings.filename_tags = names
    tags._rebuild()
    clicks = []
    tags.toggled.connect(clicks.append)
    left = QtCore.Qt.MouseButton.LeftButton

    def drag(tag, onto, dx):
        b = tags.buttons[tag]
        start = b.rect().center()
        end = tags.buttons[onto].geometry().center() + QtCore.QPoint(dx, 0)
        QtTest.QTest.mousePress(b, left, pos=start)
        for _ in range(3):  # holding still over the target must not make it jump back
            QtTest.QTest.mouseMove(b, b.mapFrom(tags, end))
        QtTest.QTest.mouseRelease(b, left, pos=b.mapFrom(tags, end))
        return list(tags.buttons)

    try:
        tags.resize(width, tags.heightForWidth(width))
        tags.show()
        for _ in range(5):
            app_setup.processEvents()
        assert drag("🏃", "d", 4) == [*names[1:], "🏃"]
        assert drag("🏃", names[1], -4) == names
        order = drag("c", "⭐", -2)
        assert order == ["🏃", "a much longer tag", "c", "⭐", "another long tag", "d"]
        assert not clicks and not any(b.isChecked() for b in tags.buttons.values())
        assert state.Settings().filename_tags == order  # remembered
        QtTest.QTest.mouseClick(tags.buttons["c"], left)
        assert clicks == ["c"]  # a plain click still tags
    finally:
        tags.close()
        run.close()
        app_setup.processEvents()
