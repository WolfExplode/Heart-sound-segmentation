"""Format a saved Analysis for the workspace summary panel."""
from datetime import datetime
from html import escape
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from pcg.analysis import Analysis
from pcg.clock import clock_text
from pcg.export import PlateauHrv
from pcg.interval_deviation import IntervalDeviation, Systole, Typical

from . import theme

RUN_SETTING_LABELS = {"analysis_start_sec": "Skipped start (s)"}


def _trust(agreement: Optional[float]) -> str:
    if agreement is None:
        return "Unknown: too few beats to check"
    level = "Yes" if agreement >= 0.6 else "Partly" if agreement >= 0.3 else "No, mostly timing error"
    return f"{level} (agreement {max(agreement, 0.0):.2f} of 1)"


def summary_html(
    a: Analysis, path: str, deviation: Optional[IntervalDeviation] = None, *, from_labels: bool = False,
    updating: bool = False, plateaus: Sequence[PlateauHrv] = (),
    systole: Optional[Systole] = None,
) -> str:
    """The panel's HTML. HRV is given as RR *deviation*, *from_labels* or from the Analysis, and may still be
    *updating*. *plateaus* are listed below it. *systole* is about the S1-S2 intervals."""
    bpm = (a.summary or {}).get("bpm") or {}
    gate = (a.summary or {}).get("gate") or {}
    hrv = (a.summary or {}).get("hrv") or {}
    mono = f"font-family:{', '.join(theme.MONO_FONTS)};"  # unquoted: it goes inside quoted attributes

    def card(label: str, value: str, color: str = theme.TEXT) -> str:
        # QTextDocument styles spans, not divs, inside table cells.
        return (f"<td bgcolor='{theme.SURFACE_3}'><span style='color:{theme.TEXT_3}'>{label}</span><br>"
                f"<span style='{mono} font-size:14pt; color:{color}'>{value}</span></td>")

    def section(title: str, rows: List[Tuple[str, str, bool]]) -> str:
        body = "".join(
            f"<tr><td style='color:{theme.TEXT_2}; padding:2px 14px 2px 4px'>{escape(k)}</td>"
            f"<td style='{mono if is_num else ''} color:{theme.TEXT}; padding:2px 0'>{escape(v)}</td></tr>"
            for k, v, is_num in rows)
        return (f"<p style='color:{theme.TEXT_3}; margin:16px 0 4px 4px'>{title}</p>"
                f"<table cellspacing='0' cellpadding='0'>{body}</table>")

    def size(t: Typical) -> str:
        return f"{t.ms:.1f} ms ({t.pct:.1f}%)" if t.ms == t.ms else "—"

    def noise(t: Typical) -> str:
        return f"{t.noise_ms:.1f} ms" if t.noise_ms == t.noise_ms else "—"

    def plateau_section() -> str:
        if not plateaus:
            return ""

        def clock(sec: float) -> str:
            text = clock_text(sec)[:8]
            return text[3:] if text.startswith("00:") else text

        def row(cells: Sequence[str], style: str) -> str:
            return "<tr>" + "".join(f"<td style='{style} padding:2px 12px 2px 4px'>{c}</td>" for c in cells) + "</tr>"

        body = row(("Time", "BPM", "RR deviation", "Noise", "From peak"), f"color:{theme.TEXT_2};")
        for p in plateaus:
            peak = "—" if p.from_peak is None else f"{'+' if p.from_peak >= 0 else '−'}{clock(abs(p.from_peak))}"
            figures = [f"{p.bpm:.0f}" if p.bpm == p.bpm else "—", size(p.deviation), noise(p.deviation)]
            body += row([f"{clock(p.start)}–{clock(p.end)}", *figures, peak], f"{mono} color:{theme.TEXT};")
        note = "Noise is what errors in timing the sounds would give on their own. Compare plateaus at the same BPM."
        if any(p.deviation.ms != p.deviation.ms for p in plateaus):
            note += " — means too few clean beats."
        return (f"<p style='color:{theme.TEXT_3}; margin:16px 0 4px 4px'>HRV of your plateaus</p>"
                f"<table cellspacing='0' cellpadding='0'>{body}</table>"
                f"<p style='color:{theme.TEXT_3}; margin:4px 0 0 4px'>{note}</p>")

    fmt = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "—"  # noqa: E731
    cards = "<table width='100%' cellspacing='4' cellpadding='8'><tr>" + "".join((
        card("Mean BPM", fmt(hrv.get("avg_bpm")), theme.METRIC),
        card("Range", f"{bpm['min_bpm']:.0f}–{bpm['max_bpm']:.0f}" if bpm else "—"),
        card("Defects", str(len(a.defects)), theme.TONES["issue"][0] if a.defects else theme.TEXT),
    )) + "</tr></table>"
    hrv_rows = []
    if deviation is not None and not len(deviation.usable) and not from_labels:
        hrv_rows = [("Typical RR deviation", "No beat intervals saved. Analyze the recording again.", False)]
    elif deviation is not None:
        typical, usable = deviation.typical(), deviation.usable
        hrv_rows = [("Typical RR deviation", size(typical), True), ("From timing noise alone", noise(typical), True)]
        if usable.any():
            hrv_rows.append(("Mean interval", f"{deviation.interval_ms[usable].mean():.0f} ms", True))
        if len(usable):
            hrv_rows.append(("Clean beat intervals", f"{100.0 * usable.mean():.0f}%", True))
    notes = ["from your labels"] * from_labels + ["updating…"] * updating
    hrv_title = "HRV" + (f" ({', '.join(notes)})" if notes else "")
    systole_rows = []
    if systole is not None:
        timed = systole.deviation.usable
        ms, pct = systole.deviation.offset()
        systole_rows = [("Against the formula", f"{ms:+.0f} ms ({pct:+.1f}%)" if ms == ms else "—", True),
                        ("Typical beat-to-beat deviation", size(systole.beat_to_beat), True),
                        ("Can beat-to-beat be trusted?", _trust(systole.agreement), False)]
        if timed.any():
            systole_rows.append(("Mean S1-S2 interval", f"{systole.deviation.interval_ms[timed].mean():.0f} ms", True))
        if len(timed):
            systole_rows.append(("S1-S2 intervals timed", f"{100.0 * timed.mean():.0f}%", True))
    gate_text = "Failed: " + "; ".join(gate.get("reasons") or []) if gate.get("failed") else "Passed"
    run_rows = [
        ("Algorithm", a.algorithm_used, False),
        ("Plausibility gate", gate_text, False),
        ("Channel", a.channel.capitalize(), False),
        ("Start BPM", f"{bpm['start_bpm']:.1f}" if bpm else "—", True),
    ]
    run_rows += [(RUN_SETTING_LABELS.get(k, k.replace("_", " ").capitalize()),
                  ("On" if v else "Off") if isinstance(v, bool) else f"{v:g}" if isinstance(v, float) else str(v),
                  isinstance(v, (int, float)) and not isinstance(v, bool))
                 for k, v in (a.run_settings or {}).items() if k in RUN_SETTING_LABELS]
    if a.cuts:
        run_rows.append(("Cuts", str(len(a.cuts)), True))
    try:
        created = datetime.fromisoformat(a.created)
        created_text = f"{created.day} {created:%b %Y, %H:%M}"
    except (TypeError, ValueError):
        created_text = str(a.created)
    file_rows = [
        ("Recording", Path(path).name, False),
        ("Analysed", created_text, False),
        ("Status", "Stale: " + "; ".join(a.stale_reasons) if a.stale_reasons else "Current", False),
        ("Fingerprint", a.fingerprint[:16], True),
    ]
    return (f"<body style='color:{theme.TEXT}'>{cards}"
            + section(hrv_title, hrv_rows) + plateau_section()
            + (section("S1-S2 interval", systole_rows) if systole_rows else "")
            + section("Run", run_rows) + section("File", file_rows) + "</body>")
