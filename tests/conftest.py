"""Shared test hygiene: dispose of Qt windows a test leaves behind.

Without this every Workspace a test builds stays alive for the rest of the session, each with
a 30 Hz playhead timer and an application-wide event filter, so later Qt tests slow to a crawl.
"""
from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _dispose_qt_windows():
    yield
    qt = sys.modules.get("PySide6.QtWidgets")
    if qt is None:
        return
    app = qt.QApplication.instance()
    if app is None:
        return
    from PySide6 import QtCore

    for w in app.topLevelWidgets():
        # Only the app's own windows: Qt-internal top levels (tooltips, popups) must not be deleted.
        if not type(w).__module__.startswith("pcg."):
            continue
        # hide() rather than close(): close() can run closeEvent prompts that would block the run.
        w.hide()
        w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()
