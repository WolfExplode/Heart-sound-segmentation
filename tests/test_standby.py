"""The processes that stay loaded for a file manager."""
import json
import os
import subprocess
import sys
import threading
import uuid

import numpy as np
import pytest
import soundfile as sf

from pcg import pipe, standby

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="named pipes are for Windows")


@pytest.fixture
def name():
    return f"pcg-test-{uuid.uuid4().hex}"


def _start(*args, **kw):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen([sys.executable, "-m", "pcg", *args], stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env, **kw)


def _beats(path, bpm=75, seconds=20, rate=4000):
    t = np.arange(seconds * rate) / rate
    x = np.random.default_rng(0).normal(0, 0.002, len(t))
    for at in np.arange(0.3, seconds - 1, 60 / bpm):
        for start, hz, size in ((at, 45, 0.8), (at + 0.3, 65, 0.5)):
            x += size * np.exp(-(((t - start) / 0.02) ** 2)) * np.sin(2 * np.pi * hz * (t - start))
    sf.write(str(path), x * 0.5, rate)
    return path


def test_messages_arrive_whole_and_in_order(name):
    listener, got = pipe.Listener(name), []

    def read():
        for m in listener:
            got.append(m)
            if m.get("last"):
                listener.close()

    reader = threading.Thread(target=read)
    reader.start()
    sent = [{"n": i, "paths": ["心音 ♡.mkv" * 9000 * (i % 2)]} for i in range(6)] + [{"last": True}]
    with open(rf"\\.\pipe\{name}", "wb") as f:
        f.write(b"not json")
    assert all(pipe.send(name, m) for m in sent)
    reader.join(10)
    assert got == sent and not pipe.send(name, {})


def test_worker_labels_and_a_newer_one_takes_over(name, tmp_path):
    rec = _beats(tmp_path / "心音.wav")
    first = _start("--library", str(tmp_path / "lib"), "standby", "--pipe", name)
    second = None
    try:
        assert json.loads(first.stdout.readline()) == {"do": "ready"}
        assert pipe.send(name, {"do": "label", "id": "7", "paths": [str(rec)]})
        done, end = json.loads(first.stdout.readline()), json.loads(first.stdout.readline())
        assert (done["do"], done["id"], done["old"], done["problems"]) == ("labelled", "7", str(rec), [])
        assert os.path.exists(done["path"]) and "bpm]" in done["path"]
        assert end == {"do": "end", "id": "7", "error": ""}
        assert pipe.send(name, {"do": "label", "id": "8", "paths": [str(tmp_path / "gone.wav")]})
        assert json.loads(first.stdout.readline())["id"] == "8"  # and it goes on after a problem
        second = _start("standby", "--pipe", name)
        assert first.wait(20) == 0
        assert json.loads(second.stdout.readline()) == {"do": "ready"}
        assert pipe.send(name, {"do": "quit"}) and second.wait(20) == 0
    finally:
        for p in (first, second):
            if p:
                p.kill()


def test_old_code_labels_nothing(name, monkeypatch, capsys):
    states = iter([(1,), (2,)])
    monkeypatch.setattr(standby, "code_state", lambda: next(states))
    monkeypatch.setattr(standby, "_load_engine", lambda: None)
    threading.Timer(0.2, lambda: pipe.send(name, {"do": "label", "id": "1", "paths": ["x.wav"]})).start()
    assert standby.worker(name, None) == 0
    assert [json.loads(x) for x in capsys.readouterr().out.splitlines()] == [{"do": "ready"}, {"do": "changed", "id": "1"}]


def test_a_waiting_window_says_when_it_is_ready_and_quits(name):
    listener, got = pipe.Listener(name + "-tell"), []
    reader = threading.Thread(target=lambda: got.append(next(iter(listener))))
    reader.start()
    waiting = _start("standby", "--window", "--pipe", name, "--tell", name + "-tell")
    try:
        reader.join(30)
        assert got == [{"do": "say", "what": "window ready"}]
        assert pipe.send(name, {"do": "quit"}) and waiting.wait(20) == 0
    finally:
        waiting.kill()


def test_the_spare_process_runs_one_command(tmp_path):
    spare = _start("spare", stdin=subprocess.PIPE)
    out, _ = spare.communicate(json.dumps(["query", str(_beats(tmp_path / "a.wav")), "--format", "json"]) + "\n", timeout=60)
    assert json.loads(out)
