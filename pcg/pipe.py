"""A named pipe that takes short JSON messages from other programs of the same user. Windows only."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import time
from typing import Any, Dict, Iterator

_ACCESS_DENIED, _PIPE_BUSY = 5, 231
_INBOUND, _FIRST_INSTANCE, _LOCAL_ONLY = 0x1, 0x80000, 0x8
_INVALID = wintypes.HANDLE(-1).value


def _kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateNamedPipeW.restype = wintypes.HANDLE
    k.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR] + [wintypes.DWORD] * 6 + [ctypes.c_void_p]
    k.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    k.DisconnectNamedPipe.argtypes = k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    return k


def send(name: str, message: Dict[str, Any], wait_sec: float = 2.0) -> bool:
    """Whether a program was listening."""
    until = time.monotonic() + wait_sec
    while True:
        try:
            with open(rf"\\.\pipe\{name}", "wb", buffering=0) as f:
                f.write(json.dumps(message).encode())
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:  # it is taking someone else's message
            if getattr(exc, "winerror", None) not in (None, _PIPE_BUSY) or time.monotonic() > until:
                return False
            time.sleep(0.01)


class Listener:
    """Takes over the name: a program that already listens to it is asked to quit."""

    def __init__(self, name: str, wait_sec: float = 15.0) -> None:
        self._k = _kernel()
        until = time.monotonic() + wait_sec
        while True:
            self._h = self._k.CreateNamedPipeW(
                rf"\\.\pipe\{name}", _INBOUND | _FIRST_INSTANCE, _LOCAL_ONLY, 1, 0, 1 << 16, 0, None)
            if self._h != _INVALID:
                return
            error = ctypes.get_last_error()
            if error not in (_ACCESS_DENIED, _PIPE_BUSY) or time.monotonic() > until:
                raise ctypes.WinError(error)
            send(name, {"do": "quit"})
            time.sleep(0.02)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Messages until ``close``. Anything that is not a JSON object is passed over."""
        while self._h is not None:
            self._k.ConnectNamedPipe(self._h, None)  # or someone was quicker, which is as good
            data, got, block = b"", wintypes.DWORD(), ctypes.create_string_buffer(1 << 16)
            while self._k.ReadFile(self._h, block, len(block), ctypes.byref(got), None) and got.value:
                data += block.raw[: got.value]
            self._k.DisconnectNamedPipe(self._h)
            try:
                message = json.loads(data)
            except ValueError:
                continue
            if isinstance(message, dict):
                yield message

    def close(self) -> None:
        """Only from the thread that reads."""
        if self._h is not None:
            self._k.CloseHandle(self._h)
            self._h = None
