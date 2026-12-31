"""Processes that have loaded everything beforehand, for a file manager that labels and opens recordings.

``worker`` labels recordings as they are sent, and tells how it went in lines of JSON on stdout.
``window`` waits for recordings, then becomes an ordinary app window. ``spare`` waits to be one run of the command line.
Each steps aside when the code has changed since it was loaded.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from pcg import deferred_scipy, pipe

_CODE = Path(__file__).resolve().parent


def code_state() -> Tuple[Tuple[str, int], ...]:
    """Changes whenever the code or the models do."""
    return tuple(sorted(
        (str(p), p.stat().st_mtime_ns) for p in _CODE.rglob("*") if p.suffix in (".py", ".npz")))


def _load_engine() -> None:
    """The first run of anything is slower, so it is had here."""
    import numpy as np

    from pcg.engine import AudioSignal, run_analysis

    deferred_scipy.load()
    run_analysis(AudioSignal(np.random.default_rng(0).normal(0, 0.1, 5 * 44100).astype(np.float32), 44100))


def _say(message: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")  # in one piece, as two threads say things
    sys.stdout.flush()


# ── labelling ────────────────────────────────────────────────────────────────
def worker(name: str, library: Optional[str]) -> int:
    """Messages: ``{"do": "label", "id", "paths"}``, ``{"do": "say", ...}`` to pass on, and ``{"do": "quit"}``."""
    state = code_state()
    jobs: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    listener = pipe.Listener(name)  # before loading, so that nothing sent meanwhile is lost

    def listen() -> None:
        for message in listener:
            if message.get("do") == "label":
                jobs.put(message)
            elif message.get("do") == "say":
                _say(message)
            elif message.get("do") == "quit":
                listener.close()
                jobs.put(None)

    threading.Thread(target=listen, daemon=True).start()
    from pcg import analysis, batch, label

    _load_engine()
    _say({"do": "ready"})
    while (job := jobs.get()) is not None:
        if code_state() != state:
            _say({"do": "changed", "id": job.get("id")})
            return 0
        try:
            paths = batch.collect(job["paths"])

            def on_done(r: label.Labelled) -> None:
                _say({"do": "labelled", "id": job.get("id"), "old": str(r.old), "path": str(r.path), "bpm": r.bpm,
                      "problems": r.problems, "warnings": r.warnings})

            # A few files are done sooner here than in new processes, which have to load everything first.
            label.label(paths, analysis.Library(library), jobs=1 if len(paths) < 4 else label.MAX_JOBS, on_done=on_done)
            _say({"do": "end", "id": job.get("id"), "error": "" if paths else "no audio files found"})
        except Exception as exc:  # noqa: BLE001
            _say({"do": "end", "id": job.get("id"), "error": f"{type(exc).__name__}: {exc}"})
    return 0


# ── the app ──────────────────────────────────────────────────────────────────
def _when_parent_ends(act) -> None:
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    parent = kernel.OpenProcess(0x00100000, False, os.getppid())  # SYNCHRONIZE

    def wait() -> None:
        if not parent or kernel.WaitForSingleObject(parent, 0xFFFFFFFF) == 0:
            act()

    threading.Thread(target=wait, daemon=True).start()


def window(name: str, library: Optional[str], tell: Optional[str] = None) -> int:
    """Message: ``{"do": "open", "paths", "analyze"}``. *tell* is the pipe of the worker that passes on "window ready"."""
    state = code_state()
    listener = pipe.Listener(name)
    given: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    used = threading.Event()
    _when_parent_ends(lambda: used.is_set() or os._exit(0))

    def listen() -> None:
        for message in listener:
            if message.get("do") in ("open", "quit"):
                used.set()
                listener.close()  # the next one needs the name
                given.put(message if message["do"] == "open" else None)

    threading.Thread(target=listen, daemon=True).start()
    with deferred_scipy.deferred():
        from pcg.app import main as app_main
        from pcg.app import state as app_state
    from PySide6 import QtCore

    app = app_main.application()
    deferred_scipy.load()
    app_state.prepare_spare()
    if tell:
        pipe.send(tell, {"do": "say", "what": "window ready"})

    def take() -> None:
        try:
            message = given.get_nowait()
        except queue.Empty:
            return
        timer.stop()
        if message is None:
            app.quit()
        elif code_state() != state:
            paths: List[str] = [str(p) for p in message.get("paths") or []]
            args = [*(["--library", library] if library else []), "app", *paths, *(["--analyze"] if message.get("analyze") else [])]
            subprocess.Popen([sys.executable, "-m", "pcg", *args], cwd=_CODE.parent)
            app.quit()
        else:
            app.window = app_main.open_window(app, message.get("paths"), library, bool(message.get("analyze")))

    timer = QtCore.QTimer(interval=15)
    timer.timeout.connect(take)
    timer.start()
    return app.exec()


# ── one run of the command line ──────────────────────────────────────────────
def spare() -> int:
    """Loads the engine, then runs the command line that comes in on stdin, as a list in JSON."""
    from pcg import cli

    _load_engine()
    line = sys.stdin.readline()
    return cli.main(json.loads(line)) if line.strip() else 0
