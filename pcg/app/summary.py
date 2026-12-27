"""Format a saved Analysis for the workspace summary panel."""
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pcg.analysis import Analysis
from pcg.clock import clock_text
from pcg.export import BPM_SUMMARY_KEYS, PlateauHrv

from . import theme

HRV_LABELS = {
    "avg_bpm": "Mean BPM", "min_bpm": "Min BPM", "max_bpm": "Max BPM", "avg_rmssdc": "RMSSDc",
    "mean_rr_ms": "Mean interval (ms)", "sdnn_ms": "SDNN (ms)", "rmssd_ms": "RMSSD (ms)", "pnn50_pct": "pNN50 (%)",
    "avg_sdnn": "SDNN, 40 beats", "avg_lf_power": "LF power", "avg_hf_power": "HF power", "avg_lf_hf_ratio": "LF/HF",
    "valid_interval_pct": "Clean beat intervals (%)", "timed_interval_pct": "Timed well enough for RMSSD (%)",
    "global_vlf_power": "VLF power (5 min)", "global_lf_power": "LF power (5 min)",
    "global_hf_power": "HF power (5 min)", "global_total_power": "Total power (5 min)",
    "global_lf_hf_ratio": "LF/HF (5 min)",
}
RUN_SETTING_LABELS = {"analysis_start_sec": "Skipped start (s)"}


def summary_html(
    a: Analysis, path: str, annotation_hrv: Optional[Dict[str, float]] = None, *, updating: bool = False,
    plateaus: Sequence[PlateauHrv] = (),
) -> str:
    """The panel's HTML. With *annotation_hrv*, the HRV figures are those from the Annotation, which may still be
    *updating* after an edit. *plateaus* are listed below them."""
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

    def plateau_section() -> str:
        if not plateaus:
            return ""

        def clock(sec: float) -> str:
            text = clock_text(sec)[:8]
            return text[3:] if text.startswith("00:") else text

        def row(cells: Sequence[str], style: str) -> str:
            return "<tr>" + "".join(f"<td style='{style} padding:2px 12px 2px 4px'>{c}</td>" for c in cells) + "</tr>"

        body = row(("Time", "BPM", "RMSSD", "SDNN", "From peak"), f"color:{theme.TEXT_2};")
        for p in plateaus:
            peak = "—" if p.from_peak is None else f"{'+' if p.from_peak >= 0 else '−'}{clock(abs(p.from_peak))}"
            figures = [f"{v:.{d}f}" if v == v else "—" for v, d in ((p.bpm, 0), (p.rmssd_ms, 1), (p.sdnn_ms, 1))]
            body += row([f"{clock(p.start)}–{clock(p.end)}", *figures, peak], f"{mono} color:{theme.TEXT};")
        note = "RMSSD and SDNN in ms, over 40 beats at a time, without the heart rate's own trend. Compare plateaus at the same BPM."
        if any(p.rmssd_ms != p.rmssd_ms for p in plateaus):
            note += " — means too short, or too few beats timed well enough."
        return (f"<p style='color:{theme.TEXT_3}; margin:16px 0 4px 4px'>HRV of your plateaus</p>"
                f"<table cellspacing='0' cellpadding='0'>{body}</table>"
                f"<p style='color:{theme.TEXT_3}; margin:4px 0 0 4px'>{note}</p>")

    fmt = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "—"  # noqa: E731
    cards = "<table width='100%' cellspacing='4' cellpadding='8'><tr>" + "".join((
        card("Mean BPM", fmt(hrv.get("avg_bpm")), theme.METRIC),
        card("Range", f"{bpm['min_bpm']:.0f}–{bpm['max_bpm']:.0f}" if bpm else "—"),
        card("Defects", str(len(a.defects)), theme.TONES["issue"][0] if a.defects else theme.TEXT),
    )) + "</tr></table>"
    shown = hrv if annotation_hrv is None else annotation_hrv
    hrv_rows = [(HRV_LABELS.get(k, k.replace("_", " ").capitalize()), f"{v:.4g}", True)
                for k, v in shown.items() if k not in BPM_SUMMARY_KEYS]
    hrv_title = "HRV" if annotation_hrv is None else f"HRV (from your labels{', updating…' if updating else ''})"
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
            + section(hrv_title, hrv_rows) + plateau_section() + section("Run", run_rows) + section("File", file_rows) + "</body>")
