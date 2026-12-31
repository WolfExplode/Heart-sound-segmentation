"""Import the engine without waiting for SciPy, which takes longer to load than the rest of the app.

Inside ``with deferred():``, ``from scipy.signal import butter`` binds a stand-in that loads SciPy when
it is first called. The engine's own imports are left as they are, because editing its sources changes
the code fingerprint and marks every saved Analysis as stale.
"""
from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
import sys
import threading
from types import ModuleType
from typing import Any, Iterator

_MODULES = ("scipy.fft", "scipy.ndimage", "scipy.signal")
# One thread loads all of SciPy: two importing parts of it at once can see half-initialized modules.
_lock = threading.RLock()
_loaded = False


def load() -> None:
    """Load SciPy now, or wait for the thread that is already doing so."""
    global _loaded
    if _loaded:
        return
    with _lock:
        for name in _MODULES:
            import_module(name)
        _loaded = True


def load_in_background() -> None:
    threading.Thread(target=load, name="load-scipy", daemon=True).start()


class _Function:
    """Stands in for one SciPy function."""

    def __init__(self, module: str, name: str) -> None:
        self._module, self._name = module, name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        load()
        return getattr(sys.modules[self._module], self._name)(*args, **kwargs)


class _Module(ModuleType):
    def __getattr__(self, name: str) -> _Function:
        if name.startswith("__"):  # the import system's own probes, such as __path__ and __spec__
            raise AttributeError(name)
        return _Function(self.__name__, name)


@contextmanager
def deferred() -> Iterator[None]:
    """Only for importing: SciPy modules that are not loaded yet are stand-ins until the block ends."""
    stand_ins = {name: _Module(name) for name in _MODULES if name not in sys.modules}
    sys.modules.update(stand_ins)
    try:
        yield
    finally:
        for name, module in stand_ins.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]
