"""Run queue, BPM filename tags, and annotated Recording discovery."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import logging
import os
from pathlib import Path
import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import unicodedata

from pcg import analysis, audio

log = logging.getLogger(__name__)


@dataclass
class RunSettings:
    channel: str = audio.CHANNEL_MIXED
    jobs: int = 1

    def engine_settings(self, start_sec: float = 0.0) -> Dict:
        return {"analysis_start_sec": float(start_sec)}

    @property
    def effective_jobs(self) -> int:
        return max(1, int(self.jobs))


@dataclass
class Job:
    path: str
    start_bpm_hint: Optional[float] = None
    start_sec: float = 0.0

    def hint(self) -> Optional[float]:
        return self.start_bpm_hint if self.start_bpm_hint is not None else start_bpm_from_filename(self.path)


@dataclass
class JobResult:
    path: str
    ok: bool
    analyses: List[str] = field(default_factory=list)
    bpm: List[Optional[Dict]] = field(default_factory=list)
    gate_failed: List[bool] = field(default_factory=list)
    gate_reasons: List[List[str]] = field(default_factory=list)
    error: str = ""
    # Set when the worker hashed the Recording itself: (fingerprint, file size, file mtime_ns).
    computed_fingerprint: Optional[Tuple[str, int, int]] = None


_TAG_TAIL_RE = re.compile(
    r"(?:\s+(?:"
    r"\[\s*\d+\s*,\s*\d+\s*-\s*\d+\s*bpm\s*\]"
    r"|\[\s*\d+\s*to\s*\d+\s*bpm\s*\]"
    r"|\[\s*\d+\s*bpm\s*\]"
    r"|\d+\s*,\s*\d+\s*-\s*\d+\s*bpm"
    r"|\d+\s*to\s*\d+\s*bpm"
    r"|\d+\s*bpm"
    r"))+$",
    re.IGNORECASE,
)
_MAX_BASENAME_LEN = 255
_MAX_FULL_PATH_LEN = 260


def start_bpm_from_filename(path: os.PathLike | str) -> Optional[float]:
    base = os.path.basename(str(path))
    for pattern in (r"(\d+)\s*,\s*\d+\s*-\s*\d+\s*bpm", r"(\d+)\s*to\s*\d+\s*bpm", r"(\d+)\s*bpm"):
        matches = list(re.finditer(pattern, base, flags=re.IGNORECASE))
        if matches:
            return float(matches[-1].group(1))
    return None


def strip_bpm_tags(stem: str) -> str:
    return _TAG_TAIL_RE.sub("", stem).rstrip()


def format_bpm_tag(start_bpm: float, min_bpm: float, max_bpm: float) -> str:
    return f"[{int(round(start_bpm))},{int(round(min_bpm))}-{int(round(max_bpm))}bpm]"


def renamed_with_bpm(path: os.PathLike | str, bpm: Dict) -> Path:
    p = Path(path)
    clean = strip_bpm_tags(p.stem)
    tag = format_bpm_tag(bpm["start_bpm"], bpm["min_bpm"], bpm["max_bpm"])
    return p.with_name((f"{clean} {tag}" if clean else tag) + p.suffix)


def rename_with_bpm(path: os.PathLike | str, bpm: Optional[Dict]) -> Tuple[Optional[Path], str]:
    if not bpm:
        return None, "no BPM result"
    src = Path(path)
    dst = renamed_with_bpm(src, bpm)
    if len(dst.name) > _MAX_BASENAME_LEN or len(str(dst.resolve())) > _MAX_FULL_PATH_LEN:
        return None, "the new name would be too long"
    if os.path.normcase(str(src.resolve())) == os.path.normcase(str(dst.resolve())):
        return None, "already tagged"
    if dst.exists():
        return None, f"{dst.name} already exists"
    from pcg import annotation

    sidecar = annotation.sidecar_path(src)
    os.rename(src, dst)
    if sidecar.exists() and not annotation.sidecar_path(dst).exists():
        os.rename(sidecar, annotation.sidecar_path(dst))
    return dst, ""


_EXT_PREFERENCE = {".wav": 2, ".flac": 1, ".mp3": 1, ".m4a": 1, ".ogg": 1, ".mp4": 1, ".mkv": 1, ".mov": 1}


def _dedupe_key(path: Path) -> str:
    stem = "".join(c for c in path.stem if unicodedata.category(c)[0] in "LNPZ")
    return " ".join(stem.split()).casefold()


def collect(paths: Iterable[os.PathLike | str]) -> List[Path]:
    best: Dict[Tuple[str, str], Tuple[int, Path]] = {}
    order: List[Tuple[str, str]] = []
    for p in audio.find_recordings(list(paths)):
        key = (os.path.normcase(str(p.parent.resolve())), _dedupe_key(p))
        score = _EXT_PREFERENCE.get(p.suffix.lower(), 0)
        if key not in best:
            order.append(key)
            best[key] = (score, p)
        elif score > best[key][0]:
            best[key] = (score, p)
    return [best[k][1] for k in order]


ProgressFn = Callable[[str, str], None]


def analyze(
    job: Job,
    settings: RunSettings,
    library_root: str,
    fingerprint: str,
    progress: Optional[Callable[[str], None]] = None,
) -> JobResult:
    try:
        lib = analysis.Library(library_root)
        built = analysis.build(
            job.path, fingerprint=fingerprint, channel=settings.channel,
            run_settings=settings.engine_settings(job.start_sec), start_bpm_hint=job.hint(),
            progress=progress,
        )
        res = JobResult(job.path, True)
        for a in built:
            res.analyses.append(str(lib.save(a)))
            res.bpm.append(a.summary.get("bpm"))
            gate = a.summary.get("gate") or {}
            res.gate_failed.append(bool(gate.get("failed")))
            res.gate_reasons.append(list(gate.get("reasons") or []))
        return res
    except Exception as e:
        log.exception("analysis failed: %s", job.path)
        return JobResult(job.path, False, error=f"{type(e).__name__}: {e}")


def _analyze_in_worker(
    job_dict: Dict, settings_dict: Dict, library_root: str, fingerprint: Optional[str],
) -> JobResult:
    logging.basicConfig(level=logging.WARNING)
    computed = None
    if fingerprint is None:
        # Hash here rather than in the parent so uncached Recordings are fingerprinted in parallel.
        try:
            st = os.stat(job_dict["path"])
            fingerprint = audio.fingerprint(job_dict["path"])
        except Exception as e:
            return JobResult(job_dict["path"], False, error=f"cannot read audio: {e}")
        computed = (fingerprint, st.st_size, st.st_mtime_ns)
    res = analyze(Job(**job_dict), RunSettings(**settings_dict), library_root, fingerprint)
    res.computed_fingerprint = computed
    return res


def _file_size(job: Job) -> int:
    try:
        return os.path.getsize(job.path)
    except OSError:
        return 0


def run(
    jobs: List[Job],
    settings: RunSettings,
    library: analysis.Library,
    on_progress: Optional[ProgressFn] = None,
    on_done: Optional[Callable[[JobResult], None]] = None,
) -> List[JobResult]:
    results: List[JobResult] = []
    prints: Dict[str, Optional[str]] = {}
    n = settings.effective_jobs
    parallel = n > 1 and len(jobs) > 1
    for job in jobs:
        try:
            # In parallel runs only cache hits are resolved here; workers hash the rest concurrently.
            prints[job.path] = library.fingerprints.lookup(job.path) if parallel else library.fingerprints.get(job.path)
        except Exception as e:
            r = JobResult(job.path, False, error=f"cannot read audio: {e}")
            results.append(r)
            if on_done:
                on_done(r)
    todo = [j for j in jobs if j.path in prints]
    if not parallel or len(todo) <= 1:
        for job in todo:
            fp = prints[job.path]
            if fp is None:
                try:
                    fp = library.fingerprints.get(job.path)
                except Exception as e:
                    r = JobResult(job.path, False, error=f"cannot read audio: {e}")
                    results.append(r)
                    if on_done:
                        on_done(r)
                    continue
            r = analyze(
                job, settings, str(library.root), fp,
                progress=(lambda m, p=job.path: on_progress(p, m)) if on_progress else None,
            )
            results.append(r)
            if on_done:
                on_done(r)
        return results

    # Longest Recordings first, so one long file is not left running alone at the end of the run.
    todo.sort(key=_file_size, reverse=True)
    with ProcessPoolExecutor(max_workers=n) as pool:
        futures = {
            pool.submit(_analyze_in_worker, asdict(job), asdict(settings), str(library.root), prints[job.path]): job
            for job in todo
        }
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except Exception as e:
                log.exception("worker failed: %s", futures[fut].path)
                r = JobResult(futures[fut].path, False, error=f"{type(e).__name__}: {e}")
            if r.computed_fingerprint is not None:
                library.fingerprints.record(r.path, *r.computed_fingerprint)
            results.append(r)
            if on_done:
                on_done(r)
    return results


def annotated_recordings(
    roots: Iterable[os.PathLike | str], library: Optional[analysis.Library] = None,
) -> List[Tuple[Path, Path]]:
    from pcg import annotation

    lib = library or analysis.Library()
    out: List[Tuple[Path, Path]] = []
    for root in map(Path, roots):
        for ann_path in sorted(root.rglob(f"*{annotation.SUFFIX}")):
            stem = ann_path.name[: -len(annotation.SUFFIX)]
            files = [p for p in ann_path.parent.iterdir() if audio.is_audio_file(p)]
            named = [p for p in files if p.stem == stem]
            if named:
                out.append((named[0], ann_path))
                continue
            try:
                fp = annotation.load(ann_path).fingerprint
            except (OSError, ValueError, KeyError):
                continue
            for p in files:
                try:
                    if lib.fingerprints.get(p) == fp:
                        out.append((p, ann_path))
                        break
                except Exception:
                    continue
    return out
