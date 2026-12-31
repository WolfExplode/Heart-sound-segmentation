"""Command line: `python -m pcg <command>`.

    label    PATHS...                          analyze, then write the BPM into the file and its name
    analyze  PATHS...                          run the engine, store Analyses in the library
    reanalyze-range RECORDING --from S --to S  rerun a selection, return labels as JSON
    query    PATHS...                          heart rate per Recording as JSON or CSV, for agents
    compare-hrv PATHS...                       HRV of rises, falls and plateaus at the same BPM, for agents
    inspect  RECORDING --from S --to S         text dump of a window
    export   RECORDING ...                     BPM CSV / beat-interval CSV / chart / summary
    separate RECORDING                         split into S1, S2 and everything else, as WAV files
    rename   PATHS...                          write each recording's BPM into its filename
    embed    PATHS...                          put each recording's BPM curve into the file itself
    app      [PATHS...] [--analyze]            open the desktop workspace (default)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import sys
from typing import List, Optional, Tuple

from pcg import deferred_scipy

with deferred_scipy.deferred():
    from pcg import (
        analysis, annotation, audio, batch, context, embed, export, hrv_compare, label, query, recording_metadata,
    )
    from pcg.export import summary_text, uncertain_bpm_series, write_bpm_csv, write_rr_csv, write_trend_csv
    from pcg.trend import bpm_peak, bpm_trend


def _utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _library(args) -> analysis.Library:
    return analysis.Library(args.library)


def open_latest(path: str, lib: analysis.Library, channel: Optional[str] = None) -> analysis.Analysis:
    fp = lib.fingerprints.get(path)
    found = lib.latest(fp, channel)
    if found is None:
        raise SystemExit(f"no Analysis for {Path(path).name} — run `python -m pcg analyze` first")
    a = lib.open(found)
    a.compare_cuts(annotation.cuts_for_recording(path, fp))
    return a


def _bpm_range(bpm) -> str:
    return f"{bpm['start_bpm']:.0f}, {bpm['min_bpm']:.0f}-{bpm['max_bpm']:.0f} BPM" if bpm else "no BPM"


def cmd_label(args) -> int:
    deferred_scipy.load_in_background()  # while FFmpeg decodes
    paths = batch.collect(args.paths)
    if not paths:
        print("no audio files found", file=sys.stderr)
        return 1

    def on_done(r: label.Labelled) -> None:
        saved = "" if r.analyzed else "  (saved Analysis)"
        print(f"{'PROBLEM' if r.problems else 'ok     '} {r.path.name}: {_bpm_range(r.bpm)}{saved}", flush=True)
        for text in [*r.problems, *(f"the BPM may be wrong: {w}" for w in r.warnings)]:
            print(f"        {text}", flush=True)

    print(f"labelling {len(paths)} recording{'s' * (len(paths) > 1)}...", flush=True)
    results = label.label(paths, _library(args), jobs=args.jobs, on_done=on_done)
    return 1 if any(r.problems for r in results) else 0


def cmd_analyze(args) -> int:
    deferred_scipy.load_in_background()  # while FFmpeg decodes
    lib = _library(args)
    paths = batch.collect(args.paths)
    if not paths:
        print("no audio files found", file=sys.stderr)
        return 1
    settings = batch.RunSettings(channel=args.channel, jobs=args.jobs)
    jobs = [batch.Job(str(p), args.start, args.cuts) for p in paths]

    def on_progress(path: str, msg: str) -> None:
        if args.progress_json:
            print(json.dumps({"progress": msg}), flush=True)
        elif args.verbose:
            print(f"  {Path(path).name}: {msg}", flush=True)

    failed = 0

    def on_done(r: batch.JobResult) -> None:
        nonlocal failed
        name = Path(r.path).name
        if args.progress_json:
            print(json.dumps({"done": r.analyses, "error": r.error}), flush=True)
        if not r.ok:
            failed += 1
            print(f"FAILED  {name}: {r.error}", flush=True)
            return
        for bpm, gate_failed, reasons in zip(r.bpm, r.gate_failed, r.gate_reasons):
            rng = _bpm_range(bpm)
            gate = f"  GATE: {'; '.join(reasons)}" if gate_failed else ""
            if not args.progress_json:
                print(f"ok      {name}: {rng}{gate}", flush=True)
        if args.rename and len(r.bpm) == 1:
            new, why = batch.rename_with_bpm(r.path, r.bpm[0])
            if not args.progress_json:
                print(f"        renamed -> {new.name}" if new else f"        not renamed: {why}", flush=True)

    batch.run(jobs, settings, lib, on_progress=on_progress, on_done=on_done)
    return 1 if failed else 0


def _selected(args) -> Optional[List[Path]]:
    """The recordings that *paths* and --match select, or None if either is wrong."""
    if args.paths == ["-"] and hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8-sig")
    names = [x.strip() for x in sys.stdin if x.strip()] if args.paths == ["-"] else args.paths
    missing = [p for p in names if not Path(p).exists()]
    if missing:
        print(f"error: no such file or folder: {', '.join(missing)}", file=sys.stderr)
        return None
    try:
        paths = query.select(names, args.match or ())
    except re.error as exc:
        print(f"error: --match is not a valid regular expression: {exc}", file=sys.stderr)
        return None
    if not paths:
        print("warning: no recordings selected", file=sys.stderr)
    return paths


def cmd_query(args) -> int:
    """Results go to stdout and everything else to stderr, so stdout always parses."""
    if args.top is not None and args.top < 1:
        print("error: --top must be at least 1", file=sys.stderr)
        return 2
    # Written so that NaN fails too
    if not args.t_from >= 0 or (args.t_to is not None and not args.t_to > args.t_from):
        print("error: --from must be 0 or more, and --to must be later than --from", file=sys.stderr)
        return 2
    paths = _selected(args)
    if paths is None:
        return 2
    done = 0

    def on_done(r: batch.JobResult) -> None:
        nonlocal done
        done += 1
        print(f"analyzed {done}: {Path(r.path).name}{'' if r.ok else ' FAILED'}", file=sys.stderr, flush=True)

    records = query.query(
        paths, _library(args), source=args.source, start=args.t_from, end=args.t_to,
        analyze=args.analyze, jobs=args.jobs, on_done=on_done,
    )
    query.write(query.document(records, (args.t_from, args.t_to), args.top), args.format, sys.stdout)
    return 1 if any(r["status"] == "error" for r in records) else 0


def cmd_compare_hrv(args) -> int:
    """Results go to stdout and everything else to stderr, like ``query``."""
    paths = _selected(args)
    if paths is None:
        return 2
    records = hrv_compare.run(paths, _library(args), source=args.source, jobs=args.jobs)
    hrv_compare.write(hrv_compare.document(records), args.format, sys.stdout)
    return 1 if any(r["status"] == "error" for r in records) else 0


def cmd_inspect(args) -> int:
    lib = _library(args)
    a = open_latest(args.recording, lib, args.channel)
    ann = None
    dis = None
    found = annotation.find_for_recording(args.recording, a.fingerprint)
    if found:
        ann = annotation.load(found)
        algo = annotation.from_states(a.states.start, a.states.end, a.states.state, sources=a.states.source)
        dis = annotation.disagreements(ann.spans, algo)
    traces = args.traces.split(",") if args.traces else None
    sys.stdout.write(context.window_text(
        a, args.t_from, args.t_to, recording_path=args.recording, visible_traces=traces,
        annotation=ann, disagreements=dis,
    ))
    return 0


def cmd_reanalyze_range(args) -> int:
    from pcg.reanalysis import run_range

    def progress(message: str) -> None:
        if args.progress_json:
            print(json.dumps({"progress": message}), flush=True)

    try:
        cuts = args.cuts
        if cuts is None:
            labelled = any(Path(args.recording).parent.glob(f"*{annotation.SUFFIX}"))  # else no need to hash the audio
            cuts = annotation.cuts_for_recording(
                args.recording, _library(args).fingerprints.get(args.recording)) if labelled else ()
        result = run_range(
            args.recording, args.t_from, args.t_to,
            channel=args.channel, context_sec=args.context, progress=progress, cuts=cuts,
        )
    except Exception as exc:
        if args.progress_json:
            print(json.dumps({"range_result": None, "error": str(exc)}), flush=True)
        else:
            print(f"Range analysis failed: {exc}", file=sys.stderr)
        return 1
    payload = {"range_result": result.to_dict()} if args.progress_json else result.to_dict()
    print(json.dumps(payload), flush=True)
    return 0


def _load_annotation(recording_path: str, a: analysis.Analysis) -> annotation.Annotation:
    found = annotation.find_for_recording(recording_path, a.fingerprint)
    if not found:
        raise SystemExit("no Annotation found next to the recording")
    return annotation.load(found)


def _bpm_series(args, a: analysis.Analysis, *, smoothed: bool = False):
    ann = _load_annotation(args.recording, a) if args.source == "annotation" else None
    try:
        return export.resolve_bpm_series(
            a, source=args.source, annotation_spans=ann and ann.spans, smoothed=smoothed, cuts=ann.cuts if ann else ())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _signal(args, a: analysis.Analysis):
    return audio.engine_signals(args.recording, a.channel)[0][1]


def cmd_export(args) -> int:
    lib = _library(args)
    a = open_latest(args.recording, lib, args.channel)
    if args.bpm_csv:
        t, b, header = _bpm_series(args, a, smoothed=False)
        write_bpm_csv(Path(args.bpm_csv), t, b, header)
        print(f"wrote {args.bpm_csv}")
    if args.rr_csv:
        ann = _load_annotation(args.recording, a) if args.source == "annotation" else None
        try:
            t, rr, used = export.resolve_rr_series(
                a, source=args.source,
                annotation_spans=ann and ann.spans,
                signal=_signal(args, a) if ann else None,
                cuts=ann.cuts if ann else (),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        write_rr_csv(Path(args.rr_csv), t, rr, used)
        print(f"wrote {args.rr_csv}")
    if args.trend_csv:
        ann = _load_annotation(args.recording, a) if args.source == "annotation" else None
        cuts = ann.cuts if ann else a.cuts
        curve = export.full_bpm_series(a, ann and ann.spans, cuts)
        try:
            marks = recording_metadata.trend_marks(recording_metadata.load(lib.root, a.fingerprint))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read the rises and falls marked by hand: {exc}") from exc
        write_trend_csv(Path(args.trend_csv), bpm_trend(*curve, marks, cuts), bpm_peak(*curve, marks, cuts))
        print(f"wrote {args.trend_csv}")
    if args.summary:
        hrv = None
        if args.source == "annotation":
            ann = _load_annotation(args.recording, a)
            hrv = export.annotation_hrv(ann.spans, _signal(args, a), a.params, ann.cuts)
        Path(args.summary).write_text(summary_text(a, hrv), encoding="utf-8")
        print(f"wrote {args.summary}")
    if args.chart:
        from pcg.app.chart import render_bpm_chart

        t, b, _ = _bpm_series(args, a, smoothed=True)
        env = a.trace("Algorithm envelope")
        if env is None:
            raise SystemExit("the Analysis has no envelope")
        uncertain = None if args.source == "annotation" else uncertain_bpm_series(a)
        chart = render_bpm_chart(t, b, env.t0, env.dt, env.y, 0.0, a.duration_sec, uncertain=uncertain)
        if not chart.save(args.chart):
            raise SystemExit(f"could not write {args.chart}")
        print(f"wrote {args.chart}")
    return 0


def cmd_separate(args) -> int:
    """Write one WAV per stem, all at the recording's own loudness."""
    from pcg import stems

    path = Path(args.recording)
    lib = _library(args)
    found = None
    if args.source != "analysis":
        found = annotation.find_for_recording(args.recording, lib.fingerprints.get(args.recording))
    if args.source == "annotation" and not found:
        raise SystemExit("no Annotation found next to the recording")
    if found:  # needs no Analysis
        ann = annotation.load(found)
        spans, cuts, channel = ann.spans, ann.cuts, args.channel or audio.CHANNEL_MIXED
    else:
        a = open_latest(args.recording, lib, args.channel)
        spans = annotation.from_states(a.states.start, a.states.end, a.states.state, sources=a.states.source)
        cuts, channel = a.cuts, a.channel
    folder = Path(args.output) if args.output else Path("outputs") / "stems" / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    print(f"using the {'Annotation' if found else 'Analysis'}")
    files = {folder / f"{name}.wav": (name,) for name in stems.STEMS}
    try:
        stems.write_wavs(args.recording, channel, spans, cuts, files)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for target in files:
        print(f"wrote {target}")
    return 0


def cmd_rename(args) -> int:
    lib = _library(args)
    for p in batch.collect(args.paths):
        fp = lib.fingerprints.get(p)
        found = lib.latest(fp, audio.CHANNEL_MIXED) or lib.latest(fp)
        if not found:
            print(f"skip    {p.name}: not analysed")
            continue
        new, why = batch.rename_with_bpm(p, analysis.load(found).summary.get("bpm"))
        print(f"renamed {p.name} -> {new.name}" if new else f"skip    {p.name}: {why}")
    return 0


def cmd_embed(args) -> int:
    lib = _library(args)
    failed = 0
    for p in audio.find_recordings(args.paths):
        changed, why = embed.embed(p, lib)
        failed += not changed and why not in embed.HARMLESS
        print(f"embedded {p.name}" if changed else f"skip     {p.name}: {why}", flush=True)
    return 1 if failed else 0


def cmd_standby(args) -> int:
    from pcg import standby

    if args.window:
        return standby.window(args.pipe, args.library, args.tell)
    return standby.worker(args.pipe, args.library)


def cmd_spare(args) -> int:
    from pcg import standby

    return standby.spare()


def cmd_app(args) -> int:
    with deferred_scipy.deferred():
        from pcg.app.main import main as app_main

    return app_main(list(args.paths), library=args.library, analyze=args.analyze)


COMMANDS = (
    "label", "analyze", "reanalyze-range", "query", "compare-hrv", "inspect", "export", "separate", "rename", "embed", "app",
    "standby", "spare",
)


def _cut_times(text: str) -> Tuple[float, ...]:
    return tuple(float(t) for t in text.split(",") if t.strip())


def _add_cuts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cuts", type=_cut_times, default=None, metavar="SEC,SEC",
                   help="where the recording is not continuous; by default the cuts marked in its Annotation")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m pcg", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--library", default=None, help="Override PCG_LIBRARY or default library folder")
    sub = ap.add_subparsers(dest="command")

    p = sub.add_parser("label", help="analyze recordings and write the BPM into the files and their names")
    p.add_argument("paths", nargs="+")
    p.add_argument("-j", "--jobs", type=int, default=label.MAX_JOBS)
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("standby", help="stay loaded, and label or open the recordings that come in on a named pipe")
    p.add_argument("--pipe", required=True)
    p.add_argument("--window", action="store_true", help="wait to be the app's window instead of labelling")
    p.add_argument("--tell", default=None, help="with --window: the pipe of the labelling one, which says when this is ready")
    p.set_defaults(func=cmd_standby)

    p = sub.add_parser("spare")  # what the app keeps ready for its first analysis
    p.set_defaults(func=cmd_spare)

    p = sub.add_parser("analyze", help="run the engine on recordings")
    p.add_argument("paths", nargs="+")
    p.add_argument("--channel", choices=audio.CHANNEL_MODES, default=audio.CHANNEL_MIXED)
    p.add_argument("--start", type=float, default=0.0)
    _add_cuts(p)
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument("--rename", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--progress-json", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("reanalyze-range", help="rerun a selection; return S1/S2 labels as JSON")
    p.add_argument("recording")
    p.add_argument("--from", dest="t_from", type=float, required=True)
    p.add_argument("--to", dest="t_to", type=float, required=True)
    p.add_argument("--channel", choices=("mixed", "left", "right"), default="mixed")
    p.add_argument("--context", type=float, default=15.0)
    _add_cuts(p)
    p.add_argument("--progress-json", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_reanalyze_range)

    p = sub.add_parser(
        "query", help="heart rate per recording as JSON or CSV",
        description="Print the highest, lowest and mean heart rate of each recording. Uses the Annotation beside a "
        "recording if there is one, otherwise its saved Analysis. Exit code: 0 done, 1 some recordings have status "
        "'error' (the others are still printed), 2 bad arguments.",
    )
    p.add_argument("paths", nargs="+", help="recordings or folders (searched recursively); '-' reads them from stdin")
    p.add_argument("--match", metavar="REGEX", action="append",
                   help="only recordings whose name or subfolder matches, ignoring case; repeat it to accept any of "
                   "several, e.g. --match exerci --match workout")
    p.add_argument("--analyze", action="store_true",
                   help="first run the engine on recordings without a result or with an outdated Analysis")
    p.add_argument("-j", "--jobs", type=int, default=1, help="recordings to process at once")
    p.add_argument("--source", choices=query.SOURCES, default="auto")
    p.add_argument("--from", dest="t_from", type=float, default=0.0, metavar="SEC")
    p.add_argument("--to", dest="t_to", type=float, default=None, metavar="SEC")
    p.add_argument("--top", type=int, metavar="N", help="only the N recordings with the highest max_bpm, highest first")
    p.add_argument("--format", choices=("json", "csv"), default="json")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser(
        "compare-hrv", help="HRV of rises, falls and plateaus at the same BPM, as JSON or CSV",
        description="Compare RMSSD between the rises, falls and plateaus of each recording, using only heart rates that "
        "both sides have. Marks made by hand in the app override the automatic ones. Reads existing results; run "
        "`analyze` first on recordings with status 'not_analyzed'. Exit codes as for `query`.",
    )
    p.add_argument("paths", nargs="+", help="recordings or folders (searched recursively); '-' reads them from stdin")
    p.add_argument("--match", metavar="REGEX", action="append", help="as for `query`")
    p.add_argument("-j", "--jobs", type=int, default=1, help="recordings to process at once")
    p.add_argument("--source", choices=query.SOURCES, default="auto")
    p.add_argument("--format", choices=("json", "csv"), default="json", help="csv has one row per comparison")
    p.set_defaults(func=cmd_compare_hrv)

    p = sub.add_parser("inspect", help="text dump of a time window")
    p.add_argument("recording")
    p.add_argument("--from", dest="t_from", type=float, required=True)
    p.add_argument("--to", dest="t_to", type=float, required=True)
    p.add_argument("--channel", default=None)
    p.add_argument("--traces", default=None)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("export", help="export BPM CSV / beat-interval CSV / summary / BPM chart")
    p.add_argument("recording")
    p.add_argument("--bpm-csv")
    p.add_argument("--rr-csv", help="one row per S1-S1 interval, in ms, for HRV tools")
    p.add_argument("--trend-csv", help="where the heart rate rises, stays level and falls, and your plateaus, before and after the peak")
    p.add_argument("--source", choices=("analysis", "annotation"), default="analysis")
    p.add_argument("--summary")
    p.add_argument("--chart")
    p.add_argument("--channel", default=None)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("separate", help="split a recording into S1, S2 and everything else, as WAV files")
    p.add_argument("recording")
    p.add_argument("-o", "--output", metavar="FOLDER", help="default: outputs/stems/<recording>")
    p.add_argument("--source", choices=query.SOURCES, default="auto",
                   help="labels to separate by; auto uses the Annotation if there is one")
    p.add_argument("--channel", choices=("mixed", "left", "right"), default=None)
    p.set_defaults(func=cmd_separate)

    p = sub.add_parser("rename", help="write BPM tags into filenames from existing Analyses")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_rename)

    p = sub.add_parser("embed", help="put BPM curves into the recordings, for file managers and other programs")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("app", help="open the desktop workspace")
    p.add_argument("paths", nargs="*")
    p.add_argument("--analyze", action="store_true")
    p.set_defaults(func=cmd_app)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    _utf8_stdio()
    argv = list(sys.argv[1:] if argv is None else argv)
    head = argv[:2] if argv[:1] == ["--library"] else []
    rest = argv[len(head) :]
    if not rest or (rest[0] not in COMMANDS and rest[0] not in ("-h", "--help")):
        if rest and not rest[0].startswith("-") and not Path(rest[0]).exists():
            # A mistyped command must not open a window, which would leave a script waiting.
            build_parser().error(f"{rest[0]!r} is neither a command ({', '.join(COMMANDS)}) nor a file")
        argv = head + ["app"] + rest
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
