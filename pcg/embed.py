"""The BPM curve kept inside the recording itself, so other programs can show it without the library.

It is JSON in the Synopsis tag, which HandBrake keeps when it is told to keep metadata; it drops tags of our own.
WAV has no Synopsis, so there it is an INFO entry. The audio is untouched, so the file stays the same Recording.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf

from pcg import analysis, annotation, audio, batch
from pcg.export import annotation_bpm_curve, full_bpm_series, reported_bpm_series
from pcg.query import find_analysis

VERSION = 1
MARK = '{"bpm_curve":'  # how our text starts, and nobody else's
MP4 = (".mp4", ".m4a", ".mov")
WAV_ENTRY = b"IBPM"
FINE_BELOW_SEC = 600.0  # shorter recordings get two values per second instead of one
NOT_ANALYSED, ALREADY = "not analysed", "already embedded"
HARMLESS = (NOT_ANALYSED, ALREADY)  # reasons for leaving a file alone that are no failure


class EmbedError(RuntimeError):
    """Why the curve cannot be put into this file."""


# ── what is stored ───────────────────────────────────────────────────────────
def document(
    times, bpm, duration: float, fingerprint: str, source: str, *, reported=None, figures: Optional[Dict] = None,
) -> Dict[str, Any]:
    """The curve at even steps from 0; None where the BPM is unknown.

    ``unsure`` lists the [first, last] steps that *reported*, the curve without doubtful stretches, leaves out.
    """
    step = 0.5 if duration < FINE_BELOW_SEC else 1.0
    grid = np.arange(0.0, duration + 1e-9, step)
    times = np.asarray(times, dtype=np.float64)

    def at_steps(y) -> np.ndarray:
        if len(times) == 0:
            return np.full(len(grid), np.nan)
        return np.interp(grid, times, np.asarray(y, dtype=np.float64), left=np.nan, right=np.nan)

    y = at_steps(bpm)
    known = np.isfinite(y)
    if not known.any():
        raise EmbedError("no BPM result")
    sure = known if reported is None else known & np.isfinite(at_steps(reported))
    trusted = y[sure] if sure.any() else y[known]
    figures = figures or {"start_bpm": trusted[0], "min_bpm": trusted.min(), "max_bpm": trusted.max()}
    edges = np.flatnonzero(np.diff(np.concatenate(([False], known & ~sure, [False])).astype(int)))
    return {
        "bpm_curve": VERSION, "recording": fingerprint, "source": source, "length": round(float(duration), 2),
        **{k: round(float(figures[f"{k}_bpm"]), 1) for k in ("start", "min", "max")},
        "step": step, "unsure": [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])],
        "bpm": [round(float(v), 1) if ok else None for v, ok in zip(y, known)],
    }


def saved_bpm(path: os.PathLike | str, lib: analysis.Library) -> Optional[Dict]:
    """Start, lowest and highest BPM of the saved Analysis, for the filename."""
    saved = find_analysis(lib, lib.fingerprints.get(path))
    return analysis.load(saved).summary.get("bpm") if saved else None


def document_for(path: Path, lib: analysis.Library, fingerprint: str) -> Dict[str, Any]:
    """From the Annotation beside the recording if it has a BPM curve, else from the saved Analysis."""
    side = annotation.find_for_recording(path, fingerprint)
    if side is not None:
        ann = annotation.load(side)
        t, bpm = annotation_bpm_curve(ann.spans, analysis.current_config_params(), ann.cuts)
        if np.isfinite(bpm).any():
            return document(t, bpm, ann.duration_sec, fingerprint, "annotation")
    saved = find_analysis(lib, fingerprint)
    if saved is None:
        raise EmbedError(NOT_ANALYSED)
    a = analysis.load(saved)
    t, bpm = full_bpm_series(a)
    return document(t, bpm, a.duration_sec, fingerprint, "analysis",
                    reported=reported_bpm_series(a)[1], figures=a.summary.get("bpm"))


# ── reading ──────────────────────────────────────────────────────────────────
def _tags(path: Path) -> Dict[str, str]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(path)],
            capture_output=True, check=True, creationflags=audio._subprocess_flags(),
        ).stdout
        found = json.loads(out.decode("utf-8", "replace"))
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise EmbedError(f"its tags cannot be read: {exc}") from exc
    tags: Dict[str, str] = {}
    for part in [*found.get("streams", []), found.get("format", {})]:  # Ogg has them on the stream
        tags.update({k.lower(): v for k, v in part.get("tags", {}).items()})
    return tags


def _text(path: Path) -> str:
    """What is where the curve goes: the curve, someone's own synopsis, or nothing."""
    tags = _tags(path)
    if path.suffix.lower() == ".wav":
        return tags.get(WAV_ENTRY.decode().lower(), "")
    text = tags.get("synopsis", "")
    # Programs that download videos write the description twice. It stays in the other tag.
    return "" if text == tags.get("description") else text


def read(path: os.PathLike | str) -> Optional[Dict[str, Any]]:
    text = _text(Path(path))
    return json.loads(text) if text.startswith(MARK) else None


# ── writing ──────────────────────────────────────────────────────────────────
def embed(path: os.PathLike | str, lib: analysis.Library) -> Tuple[bool, str]:
    """Put the BPM curve into *path*. Returns whether it changed, and why not."""
    path = Path(path)
    try:
        if audio.is_wfdb(path):
            raise EmbedError("a WFDB record has no tags")
        fingerprint = lib.fingerprints.get(path)
        doc = document_for(path, lib, fingerprint)
        text = json.dumps(doc, separators=(",", ":"), allow_nan=False)
        had = _text(path)
        if had == text:
            return False, ALREADY
        if had and not had.startswith(MARK):
            raise EmbedError("it already has a synopsis of its own")
        _replace_with_tagged(path, text, fingerprint)
        st = path.stat()
        lib.fingerprints.record(path, fingerprint, st.st_size, st.st_mtime_ns)
        return True, ""
    except (EmbedError, audio.AudioError, ValueError, struct.error) as exc:
        return False, str(exc)
    except OSError as exc:
        return False, batch._rename_error(exc)


def _replace_with_tagged(path: Path, text: str, fingerprint: str) -> None:
    """Tag a copy, and only swap it in once it holds the same audio and gives the text back."""
    st = path.stat()
    fd, name = tempfile.mkstemp(prefix=".embedding-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        kind = path.suffix.lower()
        if kind in MP4 or kind == ".wav":
            shutil.copyfile(path, tmp)
            with open(tmp, "r+b") as f:
                (_write_wav if kind == ".wav" else _write_mp4)(f, text)
        else:
            _write_ffmpeg(path, tmp, text)
        if _text(tmp) != text:
            raise EmbedError(f"{kind} files cannot hold it")
        if not _same_audio(path, tmp, fingerprint):
            raise EmbedError("the copy would not have had the same audio, so the file was left alone")
        now = path.stat()
        if (now.st_size, now.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            raise EmbedError("the file was changed meanwhile")
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        _swap(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _same_audio(old: Path, new: Path, fingerprint: str) -> bool:
    """Whether *new* is still the same Recording. Decoding hours of audio is slow, so it is the last resort."""
    kind = old.suffix.lower()
    if kind == ".wav":  # copied whole, and only added to after its audio
        a, b = sf.info(str(old)), sf.info(str(new))
        if all(getattr(a, k) == getattr(b, k) for k in ("frames", "samplerate", "channels", "subtype")):
            return True
    elif kind in MP4:
        if _media_index(old) == _media_index(new):
            return True
    elif kind in (".mkv", ".mka"):
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(_audio_packets, (old, new))
        if a and a == b:
            return True
    return audio.fingerprint(new) == fingerprint


def _media_index(path: Path) -> Tuple[List[Tuple[int, int]], List[Tuple[bytes, bytes]]]:
    """Where the media is in an MP4, and its index without the tags. The media itself is copied byte by byte."""
    with open(path, "rb") as f:
        atoms = list(_atoms(f, 0, f.seek(0, os.SEEK_END)))
        _, _, body, stop = next(a for a in atoms if a[0] == b"moov")
        f.seek(body)
        index = [a for a in _children(f.read(stop - body))[0] if a[0] != b"udta"]
    return [(a[1], a[3]) for a in atoms if a[0] == b"mdat"], index


def _audio_packets(path: Path) -> bytes:
    """The times and hashes of the compressed audio, or nothing if FFmpeg cannot tell."""
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a", "-c", "copy",
         "-f", "framehash", "-hash", "murmur3", "-"],
        capture_output=True, creationflags=audio._subprocess_flags(),
    )
    return b"" if done.returncode else done.stdout


def _swap(new: Path, old: Path) -> None:
    if sys.platform != "win32":
        shutil.copymode(old, new)
        os.replace(new, old)
        return
    # Unlike os.replace, this keeps the creation date, permissions and attributes.
    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace.argtypes = [ctypes.c_wchar_p] * 3 + [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    if not replace(str(old.resolve()), str(new.resolve()), None, 0, None, None):
        raise ctypes.WinError(ctypes.get_last_error())


def _write_ffmpeg(src: Path, dst: Path, text: str) -> None:
    more = {".ogg": ["-/metadata:s:a:0"], ".aiff": ["-write_id3v2", "1", "-/metadata"],
            ".aif": ["-write_id3v2", "1", "-/metadata"]}.get(src.suffix.lower(), ["-/metadata"])
    fd, name = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write("synopsis=" + text)
        done = subprocess.run(  # "-/" reads the value from a file: hours of BPM do not fit on a command line
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0", "-c", "copy",
             *more, name, str(dst)],
            capture_output=True, creationflags=audio._subprocess_flags(),
        )
    finally:
        os.unlink(name)
    if done.returncode:
        why = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise EmbedError(f"FFmpeg could not copy it: {why[-1] if why else done.returncode}")


def _write_wav(f: BinaryIO, text: str) -> None:
    """Add an INFO list at the end, in place of the one from last time."""
    size = f.seek(0, os.SEEK_END)
    f.seek(0)
    head = f.read(12)
    if head[:4] != b"RIFF" or head[8:] != b"WAVE":
        raise EmbedError("this kind of WAV is not supported")
    pos = 12
    while pos + 8 <= size:
        f.seek(pos)
        name, length = struct.unpack("<4sI", f.read(8))
        end = pos + 8 + length + (length & 1)
        if name == b"LIST" and f.read(8) == b"INFO" + WAV_ENTRY:
            if end >= size:
                size = pos
                break
            f.seek(pos)
            f.write(b"JUNK")
        pos = end
    if pos not in (size, size + 1):  # one byte over: the last chunk was not padded
        raise EmbedError("this WAV file is damaged or has something after its end")
    data = text.encode() + b"\0"
    data += b"\0" * (len(data) & 1)
    chunk = struct.pack("<4sI4s4sI", b"LIST", 12 + len(data), b"INFO", WAV_ENTRY, len(data)) + data
    if pos + len(chunk) - 8 > 0xFFFFFFFF:
        raise EmbedError("a WAV file cannot be larger than 4 GB")
    f.truncate(pos)
    f.seek(pos)
    f.write(chunk)
    f.seek(4)
    f.write(struct.pack("<I", pos + len(chunk) - 8))


Atom = Tuple[bytes, int, int, int]  # name, start, start of its contents, end


def _atoms(f: BinaryIO, pos: int, end: int) -> Iterator[Atom]:
    while pos + 8 <= end:
        f.seek(pos)
        size, name = struct.unpack(">I4s", f.read(8))
        body = pos + 8
        if size == 1:
            size, body = struct.unpack(">Q", f.read(8))[0], pos + 16
        elif size == 0:
            size = end - pos
        if size < body - pos or pos + size > end:
            raise EmbedError("this MP4 file is damaged")
        yield name, pos, body, pos + size
        pos += size


def _atom(name: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), name) + body


def _children(data: bytes) -> Tuple[List[Tuple[bytes, bytes]], bytes]:
    """The atoms in *data*, and what follows them: QuickTime may end a list with four zero bytes."""
    out, pos = [], 0
    while pos + 8 <= len(data):
        size, name = struct.unpack_from(">I4s", data, pos)
        if size < 8 or pos + size > len(data):
            raise EmbedError("this MP4 file has tags of an unknown form")
        out.append((name, data[pos + 8:pos + size]))
        pos += size
    return out, data[pos:]


def _with_child(data: bytes, name: bytes, change) -> bytes:
    """*data* with the contents of its first *name* atom, or b"" if there is none, passed through *change*."""
    atoms, rest = _children(data)
    at = next((i for i, a in enumerate(atoms) if a[0] == name), len(atoms))
    atoms[at:at + 1] = [(name, change(atoms[at][1] if at < len(atoms) else b""))]
    return b"".join(_atom(*a) for a in atoms) + rest


def _tagged_moov(moov: bytes, text: str) -> bytes:
    value = _atom(b"data", struct.pack(">II", 1, 0) + text.encode())  # 1: UTF-8

    def meta(data: bytes) -> bytes:
        if not data:
            data = bytes(4) + _atom(b"hdlr", bytes(8) + b"mdirappl" + bytes(9))
        start = 0 if data[4:8] == b"hdlr" else 4  # QuickTime leaves out the version
        kind = next((body[8:12] for name, body in _children(data[start:])[0] if name == b"hdlr"), b"")
        if kind != b"mdir":
            raise EmbedError("this MP4 file has tags of an unknown form")
        return data[:start] + _with_child(data[start:], b"ilst", lambda d: _with_child(d, b"ldes", lambda _: value))

    return _with_child(moov, b"udta", lambda d: _with_child(d, b"meta", meta))


def _write_mp4(f: BinaryIO, text: str) -> None:
    """Rewrite only the index. It goes to the end of the file, so the media stays where the index says it is."""
    end = f.seek(0, os.SEEK_END)
    atoms = list(_atoms(f, 0, end))
    found = [a for a in atoms if a[0] == b"moov"]
    if len(found) != 1 or any(a[0] == b"moof" for a in atoms):
        raise EmbedError("this kind of MP4 is not supported")
    _, pos, body, stop = found[0]
    f.seek(body)
    moov = _atom(b"moov", _tagged_moov(f.read(stop - body), text))
    if stop == end:
        f.truncate(pos)
    else:
        f.seek(atoms[-1][1])
        if f.read(4) == bytes(4):  # "until the end of the file", so nothing can follow it
            raise EmbedError("this kind of MP4 is not supported")
        f.seek(pos + 4)
        f.write(b"free")
    f.seek(0, os.SEEK_END)
    f.write(moov)
