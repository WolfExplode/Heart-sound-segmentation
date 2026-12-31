"""Everything a file manager needs for a recording in one go: analyze it, put the BPM curve into it and the BPM into its name."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from pcg import analysis, annotation, audio, batch, embed
from pcg.query import find_analysis

MAX_JOBS = 4


@dataclass
class Labelled:
    old: Path
    path: Path  # where it is now
    bpm: Optional[Dict]
    analyzed: bool  # False: the saved Analysis was still current
    problems: List[str]  # what could not be done
    warnings: List[str]  # why the BPM may be wrong


def _saved(path: Path, lib: analysis.Library) -> Optional[analysis.Analysis]:
    """The saved Analysis of an unchanged file, with the reasons it is stale; it decodes nothing."""
    fingerprint = lib.fingerprints.lookup(path)
    found = find_analysis(lib, fingerprint) if fingerprint else None
    if found is None:
        return None
    a = lib.open(found)
    a.compare_cuts(annotation.cuts_for_recording(path, fingerprint))
    return a


def _write(path: Path, bpm: Optional[Dict], lib: analysis.Library) -> Tuple[Path, List[str]]:
    problems = []
    changed, why = embed.embed(path, lib)
    if not changed and why != embed.ALREADY:
        problems.append(f"curve not embedded: {why}")
    fingerprint = lib.fingerprints.lookup(path)
    new, why = batch.rename_with_bpm(path, bpm)
    if why and why != batch.ALREADY_TAGGED:
        problems.append(f"not renamed: {why}")
    if new is None:
        return path, problems
    if fingerprint:  # the audio is the same, so the new name needs no second hashing
        st = os.stat(new)
        lib.fingerprints.record(new, fingerprint, st.st_size, st.st_mtime_ns)
    return new, problems


def label(
    paths: Iterable[os.PathLike | str],
    lib: analysis.Library,
    *,
    jobs: int = MAX_JOBS,
    on_progress: Optional[batch.ProgressFn] = None,
    on_done: Optional[Callable[[Labelled], None]] = None,
) -> List[Labelled]:
    """Files whose saved Analysis is stale are analyzed again, with the channel and start it had."""
    results: List[Labelled] = []

    def finish(path: Path, bpm: Optional[Dict], gate: Dict, analyzed: bool) -> None:
        now, problems = _write(path, bpm, lib)
        done(Labelled(path, now, bpm, analyzed, problems, list(gate.get("reasons") or []) if gate.get("failed") else []))

    def done(result: Labelled) -> None:
        results.append(result)
        if on_done:
            on_done(result)

    def analyzed(r: batch.JobResult) -> None:
        if r.ok:
            finish(Path(r.path), r.bpm[0], {"failed": r.gate_failed[0], "reasons": r.gate_reasons[0]}, True)
        else:
            done(Labelled(Path(r.path), Path(r.path), None, True, [r.error], []))

    todo: Dict[str, List[batch.Job]] = defaultdict(list)  # by channel
    for path in paths:
        path = Path(path)
        try:
            a = _saved(path, lib)
        except Exception:  # an Analysis that cannot be read is made again
            a = None
        if a is not None and not a.is_stale:
            finish(path, a.summary.get("bpm"), a.summary.get("gate") or {}, False)
            continue
        start = float(a.run_settings.get("analysis_start_sec", 0.0)) if a else 0.0
        todo[a.channel if a else audio.CHANNEL_MIXED].append(batch.Job(str(path), start))
    for channel, group in todo.items():
        settings = batch.RunSettings(channel=channel, jobs=min(jobs, len(group)))
        batch.run(group, settings, lib, on_progress=on_progress, on_done=analyzed)
    return results
