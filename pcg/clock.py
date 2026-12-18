"""Time formatting shared by the app, CLI, and export layer."""
from __future__ import annotations


def clock_text(seconds: float) -> str:
    """Format seconds as hh:mm:ss.xxx with millisecond rounding."""
    ms = int(round(abs(seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    sign = "-" if seconds < 0 and (h or m or s or ms) else ""
    return f"{sign}{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
