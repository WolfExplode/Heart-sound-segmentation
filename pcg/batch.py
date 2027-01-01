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
    start_sec: float = 0.0
    cuts: Optional[Tuple[float, ...]] = None  # None: those marked in the Annotation beside the recording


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
DEFAULT_TAGS = ("🏃", "💦", "⭐", "🌟")  # filename tags the app offers until the user changes them
_SYMBOL_TAIL_RE = re.compile(r"[^\w()\[\]]+$")
_OWN_BPM_TAG_RE = re.compile(r"\[\d+,\d+-\d+bpm\]")
ALREADY_TAGGED = "already tagged"
_MAX_BASENAME_LEN = 255
_MAX_FULL_PATH_LEN = 260


def strip_bpm_tags(stem: str) -> str:
    return _TAG_TAIL_RE.sub("", stem).rstrip()


def format_bpm_tag(start_bpm: float, min_bpm: float, max_bpm: float) -> str:
    return f"[{int(round(start_bpm))},{int(round(min_bpm))}-{int(round(max_bpm))}bpm]"


def renamed_with_bpm(path: os.PathLike | str, bpm: Dict) -> Path:
    p = Path(path)
    stem, after = p.stem, ""
    tag = format_bpm_tag(bpm["start_bpm"], bpm["min_bpm"], bpm["max_bpm"])
    if strip_bpm_tags(stem) == stem:  # no BPM at the end, but it may be followed by other tags
        symbols = _SYMBOL_TAIL_RE.search(stem)
        own = list(_OWN_BPM_TAG_RE.finditer(stem))
        if symbols and strip_bpm_tags(stem[:symbols.start()]) != stem[:symbols.start()]:
            stem, after = stem[:symbols.start()], symbols.group().rstrip()  # "rec 120bpm⭐"
        elif own:
            stem, after = stem[:own[-1].end()], stem[own[-1].end():]  # "rec [100,80-206bpm] after exercise"
    clean = strip_bpm_tags(stem)
    return p.with_name((f"{clean} {tag}" if clean else tag) + after + p.suffix)


def tag_problem(tag: str) -> str:
    """Why *tag* cannot be part of a filename; empty if it can."""
    if not tag:
        return "Enter an emoji or some text"
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', tag):
        return 'A filename cannot contain any of < > : " / \\ | ? *'
    return ""


def _tag_re(tag: str) -> re.Pattern:
    """Match whole words only, and an emoji only when it is not part of a longer one (🏃 in 🏃‍♀️)."""
    core = tag.rstrip("\ufe0f") or tag  # emoji are typed with and without this presentation mark
    before = r"(?<!\w)" if re.match(r"\w", core[0]) else r"(?<!\u200d)"
    after = r"(?!\w)" if re.match(r"\w", core[-1]) else r"\ufe0f?(?![\ufe0f\u200d\U0001F3FB-\U0001F3FF])"
    return re.compile(rf"\s*{before}{re.escape(core)}{after}\s*")


def has_tag(path: os.PathLike | str, tag: str) -> bool:
    return bool(_tag_re(tag).search(Path(path).stem))


def renamed_with_tag(path: os.PathLike | str, tag: str, on: bool) -> Path:
    """Add *tag* at the end of the name, or remove it wherever it is in the name."""
    p = Path(path)
    if on:
        return p if has_tag(p, tag) else p.with_name(f"{p.stem} {tag}{p.suffix}")
    stem = _tag_re(tag).sub(lambda m: " " if m.group() != m.group().strip() else "", p.stem).strip()
    return p.with_name(stem + p.suffix) if stem else p


def rename_with_bpm(path: os.PathLike | str, bpm: Optional[Dict]) -> Tuple[Optional[Path], str]:
    if not bpm:
        return None, "no BPM result"
    return _rename(Path(path), renamed_with_bpm(path, bpm), ALREADY_TAGGED)


def rename_with_tag(path: os.PathLike | str, tag: str, on: bool) -> Tuple[Optional[Path], str]:
    if not on and has_tag(path, tag) and renamed_with_tag(path, tag, on) == Path(path):
        return None, "the name has nothing else in it"
    return _rename(Path(path), renamed_with_tag(path, tag, on), "already tagged" if on else "not tagged")


def _rename(src: Path, dst: Path, unchanged: str) -> Tuple[Optional[Path], str]:
    """Rename a Recording and its label file together."""
    if audio.is_wfdb(src):
        return None, "a WFDB header must keep its name"
    if len(dst.name) > _MAX_BASENAME_LEN or len(str(dst.resolve())) > _MAX_FULL_PATH_LEN:
        return None, "the new name would be too long"
    if os.path.normcase(str(src.resolve())) == os.path.normcase(str(dst.resolve())):
        return None, unchanged
    if dst.exists():
        return None, f"{dst.name} already exists"
    from pcg import annotation

    sidecars = annotation.renamed_sidecars(src, dst)
    sidecar, new_sidecar = next((pair for pair in sidecars if pair[0].exists()), sidecars[-1])
    try:
        os.rename(src, dst)
    except OSError as exc:
        return None, _rename_error(exc)
    try:
        if sidecar.exists() and not new_sidecar.exists():
            os.rename(sidecar, new_sidecar)
    except OSError as exc:
        try:
            os.rename(dst, src)  # keep the recording and its labels under one name
        except OSError:
            return dst, f"its label file kept the old name: {_rename_error(exc)}"
        return None, f"its label file could not be renamed: {_rename_error(exc)}"
    return dst, ""


def _rename_error(exc: OSError) -> str:
    if getattr(exc, "winerror", None) == 32:  # ERROR_SHARING_VIOLATION
        return "the file is in use; close whatever has it open and try again"
    return exc.strerror or str(exc)


_EXT_PREFERENCE = {".wav": 2, ".flac": 1, ".mp3": 1, ".m4a": 1, ".ogg": 1, ".opus": 1, ".mka": 1, ".mp4": 1, ".mkv": 1, ".mov": 1}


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
    decoded: Optional[audio.Audio] = None,
) -> JobResult:
    from pcg import annotation

    try:
        lib = analysis.Library(library_root)
        cuts = annotation.cuts_for_recording(job.path, fingerprint) if job.cuts is None else job.cuts
        built = analysis.build(
            job.path, fingerprint=fingerprint, channel=settings.channel,
            run_settings=settings.engine_settings(job.start_sec),
            progress=progress, cuts=cuts, decoded=decoded,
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
    computed = decoded = None
    if fingerprint is None:
        # Hash here rather than in the parent so uncached Recordings are fingerprinted in parallel.
        try:
            st = os.stat(job_dict["path"])
            fingerprint, decoded = audio.identify(job_dict["path"])
        except Exception as e:
            return JobResult(job_dict["path"], False, error=f"cannot read audio: {e}")
        computed = (fingerprint, st.st_size, st.st_mtime_ns)
    res = analyze(Job(**job_dict), RunSettings(**settings_dict), library_root, fingerprint, decoded=decoded)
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
            prints[job.path] = library.fingerprints.lookup(job.path)  # the rest are hashed when it is their turn
        except Exception as e:
            r = JobResult(job.path, False, error=f"cannot read audio: {e}")
            results.append(r)
            if on_done:
                on_done(r)
    todo = [j for j in jobs if j.path in prints]
    if not parallel or len(todo) <= 1:
        for job in todo:
            fp, decoded = prints[job.path], None
            if fp is None:
                try:
                    fp, decoded = library.fingerprints.identify(job.path)
                except Exception as e:
                    r = JobResult(job.path, False, error=f"cannot read audio: {e}")
                    results.append(r)
                    if on_done:
                        on_done(r)
                    continue
            r = analyze(
                job, settings, str(library.root), fp,
                progress=(lambda m, p=job.path: on_progress(p, m)) if on_progress else None,
                decoded=decoded,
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
            # Several formats can share the stem; then only the fingerprint tells which one was annotated.
            if len(named) == 1:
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
