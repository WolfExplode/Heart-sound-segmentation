"""The app starts without SciPy, and deferred functions still give SciPy's results."""
import os
import subprocess
import sys


def _run(code: str) -> None:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_importing_the_cli_and_app_does_not_load_scipy():
    _run("""
import sys
import pcg.cli
with pcg.cli.deferred_scipy.deferred():
    import pcg.app.main
assert not [m for m in sys.modules if m.split(".")[0] == "scipy"]
""")


def test_deferred_functions_match_scipy_from_several_threads():
    _run("""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pcg.cli
from pcg.engine import signal
from pcg import deferred_scipy
x = np.random.default_rng(0).normal(size=4000)
deferred_scipy.load_in_background()
with ThreadPoolExecutor(4) as pool:
    got = list(pool.map(lambda _: signal.sosfiltfilt(signal.butter(4, 0.2, output="sos"), x), range(8)))
import scipy.signal
want = scipy.signal.sosfiltfilt(scipy.signal.butter(4, 0.2, output="sos"), x)
assert all(np.array_equal(g, want) for g in got)
""")


def test_stand_ins_are_removed_and_loaded_modules_are_kept():
    _run("""
import sys
from pcg import deferred_scipy
try:
    with deferred_scipy.deferred():
        raise RuntimeError
except RuntimeError:
    pass
assert "scipy.signal" not in sys.modules
import scipy.signal
with deferred_scipy.deferred():
    from scipy.signal import butter
assert butter is scipy.signal.butter
""")
