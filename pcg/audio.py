"""Single audio decoding & Recording identity module for the entire repository.

A Recording is identified by a blake2b hash of its decoded audio samples (never by
filename). Decoding uses soundfile directly with a native ffmpeg/ffprobe subprocess
fallback for container formats (.m4a, .mka, .mp4, .mkv, .mov) — zero pydub dependency.
The engine (`pcg.engine`) never touches disk or spawns subprocesses: every caller
decodes here and passes an in-memory `AudioSignal`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf

from pcg.engine.config import SignalConfig
from pcg.engine.signal import apply_bandpass_only
from pcg.engine.types import AudioSignal

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aiff", ".aif", ".mka", ".mp4", ".mkv", ".mov")

WFDB_EXTENSION = ".hea"
WFDB_HEART_SOUND_NAMES = ("pcg", "digital_stethoscope")
_WFDB_DTYPES = {"16": "<i2", "32": "<i4"}

CHANNEL_MIXED = "mixed"
CHANNEL_LEFT = "left"
CHANNEL_RIGHT = "right"
CHANNEL_ALL = "all"
CHANNEL_MODES = (CHANNEL_MIXED, CHANNEL_LEFT, CHANNEL_RIGHT, CHANNEL_ALL)

_FINGERPRINT_VERSION = "a1"
_BLOCK_FRAMES = 1 << 20


class AudioError(RuntimeError):
    """Raised when an audio file cannot be decoded or a channel mode is invalid."""


@dataclass(frozen=True)
class Audio:
    """Decoded multi-channel audio: float32 samples shaped ``(frames, channels)``."""

    samples: np.ndarray
    sample_rate: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_sec(self) -> float:
        return self.samples.shape[0] / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def channel(self, mode: str = CHANNEL_MIXED) -> np.ndarray:
        """Mono float32 array for a single channel mode."""
        if mode == CHANNEL_MIXED or self.channels == 1:
            return self.samples.mean(axis=1, dtype=np.float32) if self.channels > 1 else self.samples[:, 0]
        if self.channels > 2:
            raise AudioError(f"{self.channels}-channel audio: left/right selection supports stereo only")
        if mode == CHANNEL_LEFT:
            return self.samples[:, 0]
        if mode == CHANNEL_RIGHT:
            return self.samples[:, 1]
        raise AudioError(f"Unsupported single-channel mode {mode!r}")

    def to_signal(self, mode: str = CHANNEL_MIXED) -> AudioSignal:
        return AudioSignal(self.channel(mode), self.sample_rate)


def is_audio_file(path: os.PathLike | str) -> bool:
    p = Path(path)
    return p.suffix.lower() in AUDIO_EXTENSIONS or (is_wfdb(p) and _wfdb_layout(p) is not None)


def is_wfdb(path: os.PathLike | str) -> bool:
    return Path(path).suffix.lower() == WFDB_EXTENSION


def _wfdb_layout(header: Path) -> Optional[Tuple[Path, str, int, int, int]]:
    """``(data file, dtype, channels, heart sound channel, sample rate)``, or None if there is no readable one."""
    try:
        text = header.read_text(encoding="utf-8", errors="replace")
        lines = [x.split() for x in text.splitlines() if x.strip() and not x.startswith("#")]
        channels, rate = int(lines[0][1]), int(float(lines[0][2].split("/")[0]))
        signals = lines[1 : channels + 1]
        names = [x[-1].lower() for x in signals]
        column = next((names.index(n) for n in WFDB_HEART_SOUND_NAMES if n in names), None)
        if column is None or rate <= 0 or len(signals) != channels or len({(x[0], x[1]) for x in signals}) != 1:
            return None
        dtype = _WFDB_DTYPES.get(signals[0][1])
        data = header.with_name(Path(signals[0][0]).name)  # never outside the header's folder
        return (data, dtype, channels, column, rate) if dtype and data.is_file() else None
    except (OSError, ValueError, IndexError):
        return None


def _read_wfdb(header: Path) -> Tuple[np.ndarray, int]:
    """The heart sound of a WFDB record as stored integers, shaped ``(frames, 1)``."""
    layout = _wfdb_layout(header)
    if layout is None:
        raise AudioError(f"{header.name}: no 16- or 32-bit heart sound signal")
    data, dtype, channels, column, rate = layout
    raw = np.memmap(data, dtype=dtype, mode="r")
    return np.array(raw[: len(raw) // channels * channels].reshape(-1, channels)[:, [column]]), rate


def _wfdb_audio(header: Path) -> Audio:
    raw, rate = _read_wfdb(header)
    x = raw.astype(np.float64)
    missing = raw == np.iinfo(raw.dtype).min  # WFDB's marker for a lost sample
    if missing.all():
        raise AudioError(f"{header.name}: the heart sound signal is empty")
    x -= np.median(x[~missing])  # often stored with a large offset
    x[missing] = 0.0
    return Audio((x / max(1.0, float(np.abs(x).max()))).astype(np.float32), rate)


def _subprocess_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _decode_ffmpeg(path: Path) -> Tuple[np.ndarray, int]:
    """Decode any ffmpeg-supported container into float32 ``(frames, channels)``."""
    flags = _subprocess_flags()
    try:
        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate,channels", "-of", "json", str(path),
            ],
            creationflags=flags,
            text=True,
        )
        streams = json.loads(probe).get("streams") or []
        if not streams:
            raise AudioError(f"No audio stream found in {path.name}")
        sr = int(streams[0]["sample_rate"])
        channels = max(1, int(streams[0].get("channels", 1)))
        # Through a file, because a pipe on Windows passes 4 KB at a time, which takes up to ten times as long as decoding.
        fd, name = tempfile.mkstemp(prefix="pcg-", suffix=".f32")
        os.close(fd)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path),
                    "-vn", "-map", "0:a:0", "-f", "f32le", name,
                ],
                check=True, creationflags=flags,
            )
            arr = np.fromfile(name, dtype="<f4")
        finally:
            os.unlink(name)
    except AudioError:
        raise
    except Exception as exc:
        raise AudioError(f"Cannot decode {path.name} via ffmpeg: {exc}") from exc
    n_frames = arr.size // channels
    shaped = np.ascontiguousarray(arr[: n_frames * channels].reshape(n_frames, channels), dtype=np.float32)
    return shaped, sr


def _soundfile_dtype(info) -> str:
    sub = (info.subtype or "").upper()
    if sub.startswith("PCM_") or sub in ("ULAW", "ALAW"):
        return "int16" if sub in ("PCM_S8", "PCM_U8", "PCM_16", "ULAW", "ALAW") else "int32"
    return "float64" if sub == "DOUBLE" else "float32"


def _pcm16_blocks(samples: np.ndarray) -> Iterator[np.ndarray]:
    for i in range(0, len(samples), _BLOCK_FRAMES):
        yield np.clip(np.rint(samples[i:i + _BLOCK_FRAMES] * 32767.0), -32768, 32767).astype(np.int16)


def _decoded_blocks(path: Path) -> Tuple[int, int, Iterator[np.ndarray], Optional[Audio]]:
    """``(sample_rate, channels, native-dtype blocks)`` for canonical fingerprinting, and the audio if FFmpeg decoded it."""
    if is_wfdb(path):
        raw, rate = _read_wfdb(path)
        return rate, 1, iter([raw]), None
    try:
        info = sf.info(str(path))
        dtype = _soundfile_dtype(info)
        blocks = sf.blocks(str(path), blocksize=_BLOCK_FRAMES, dtype=dtype, always_2d=True)
        return int(info.samplerate), int(info.channels), blocks, None
    except (sf.LibsndfileError, RuntimeError):
        samples, sr = _decode_ffmpeg(path)
        return sr, int(samples.shape[1]), _pcm16_blocks(samples), Audio(samples, sr)


def fingerprint(path: os.PathLike | str) -> str:
    """Content hash of decoded audio samples, sample rate, and channel count."""
    return identify(path)[0]


def identify(path: os.PathLike | str) -> Tuple[str, Optional[Audio]]:
    """The fingerprint, and the same as ``load`` if that was decoded on the way, so it need not be done again."""
    sr, ch, blocks, decoded = _decoded_blocks(Path(path))
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{_FINGERPRINT_VERSION}:{sr}:{ch}:".encode())
    for block in blocks:
        h.update(np.ascontiguousarray(block).tobytes())
    return h.hexdigest(), decoded


class FingerprintCache:
    """Caches Recording fingerprints by ``(resolved_path, size, mtime_ns)``."""

    def __init__(self, cache_file: Path):
        self.cache_file = Path(cache_file)
        self._entries: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        try:
            loaded = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._entries = loaded
        except (OSError, ValueError):
            pass

    def get(self, path: os.PathLike | str) -> str:
        return self.identify(path)[0]

    def identify(self, path: os.PathLike | str) -> Tuple[str, Optional[Audio]]:
        """Like ``audio.identify``; without the audio if the fingerprint is cached."""
        p = Path(path).resolve()
        st = p.stat()
        hit = self._lookup(p, st)
        if hit is not None:
            return hit, None
        fp, decoded = identify(p)
        self.record(p, fp, st.st_size, st.st_mtime_ns)
        return fp, decoded

    def lookup(self, path: os.PathLike | str) -> Optional[str]:
        """Cached fingerprint if the file is unchanged since it was hashed; never decodes audio."""
        p = Path(path).resolve()
        return self._lookup(p, p.stat())

    def _lookup(self, p: Path, st: os.stat_result) -> Optional[str]:
        with self._lock:
            hit = self._entries.get(os.path.normcase(str(p)))
        if hit and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
            return hit["fingerprint"]
        return None

    def record(self, path: os.PathLike | str, fp: str, size: int, mtime_ns: int) -> None:
        """Store a fingerprint computed elsewhere (e.g. a batch worker) for the file state it hashed."""
        key = os.path.normcase(str(Path(path).resolve()))
        with self._lock:
            self._entries[key] = {"size": int(size), "mtime_ns": int(mtime_ns), "fingerprint": fp}
            self._save()

    def _save(self) -> None:
        # The workspace and its `pcg analyze` child process share this file: each writer
        # needs its own temp name so one cannot replace or truncate the other's half-written file.
        tmp = self.cache_file.with_name(f"{self.cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._entries, indent=0), encoding="utf-8")
            os.replace(tmp, self.cache_file)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def load(path: os.PathLike | str) -> Audio:
    """Decode an entire recording to float32 ``(frames, channels)``."""
    p = Path(path)
    if is_wfdb(p):
        return _wfdb_audio(p)
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        return Audio(np.ascontiguousarray(data, dtype=np.float32), int(round(float(sr))))
    except (sf.LibsndfileError, RuntimeError):
        samples, sr = _decode_ffmpeg(p)
        return Audio(samples, sr)


def load_signal(path: os.PathLike | str, channel: str = CHANNEL_MIXED) -> AudioSignal:
    """Decode one channel (or mixed mono) directly into an in-memory ``AudioSignal``."""
    return load(path).to_signal(channel)


def load_range(path: os.PathLike | str, start: float, end: float) -> Tuple[Audio, float]:
    """Decode ``[start, end)`` seconds, returning ``(Audio, sample_aligned_offset_sec)``."""
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
        raise ValueError("audio range requires finite times with 0 <= start < end")
    p = Path(path)
    try:
        with sf.SoundFile(str(p)) as source:
            sr = int(source.samplerate)
            first = int(np.floor(start * sr))
            stop = min(len(source), int(np.ceil(end * sr)))
            if first >= stop:
                raise ValueError("audio range is outside the recording")
            source.seek(first)
            samples = source.read(stop - first, dtype="float32", always_2d=True)
            return Audio(np.ascontiguousarray(samples, dtype=np.float32), sr), first / float(sr)
    except (sf.LibsndfileError, RuntimeError):
        audio = load(p)
        sr = audio.sample_rate
        first = int(np.floor(start * sr))
        stop = min(len(audio.samples), int(np.ceil(end * sr)))
        if first >= stop:
            raise ValueError("audio range is outside the recording")
        return Audio(np.ascontiguousarray(audio.samples[first:stop]), sr), first / float(sr)


def engine_signals(
    path: os.PathLike | str, channel_mode: str = CHANNEL_MIXED, decoded: Optional[Audio] = None,
) -> List[Tuple[str, AudioSignal]]:
    """Decode ``path`` once, unless it is *decoded*, into one ``(channel_name, AudioSignal)`` pair per requested channel."""
    if channel_mode not in CHANNEL_MODES:
        raise ValueError(f"channel mode {channel_mode!r}; expected one of {CHANNEL_MODES}")
    audio = decoded if decoded is not None else load(path)
    if audio.channels == 1 or channel_mode == CHANNEL_MIXED:
        wanted = [CHANNEL_MIXED]
    elif channel_mode == CHANNEL_ALL:
        wanted = [CHANNEL_LEFT, CHANNEL_RIGHT]
    else:
        wanted = [channel_mode]
    return [(ch, audio.to_signal(ch)) for ch in wanted]


def duration_sec(path: os.PathLike | str) -> Optional[float]:
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return None


def bandpassed(signal: np.ndarray, sample_rate: int, cfg: Optional[SignalConfig] = None) -> np.ndarray:
    """Apply the engine's bandpass filter for playback listening, peak-normalized."""
    filtered = apply_bandpass_only(np.asarray(signal, dtype=np.float64), int(sample_rate), cfg or SignalConfig())
    peak = float(np.max(np.abs(filtered))) if filtered.size else 0.0
    return (filtered / peak if peak > 0 else filtered).astype(np.float32)


def find_recordings(paths: List[os.PathLike | str]) -> List[Path]:
    """Expand files/folders recursively into unique audio paths, preserving discovery order."""
    seen, out = set(), []
    for p in map(Path, paths):
        candidates = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
        for q in candidates:
            key = os.path.normcase(str(q.resolve()))
            if is_audio_file(q) and key not in seen:
                seen.add(key)
                out.append(q)
    return out


def is_inside(path: os.PathLike | str, folders: List[os.PathLike | str]) -> bool:
    """True if *path* lies inside any of *folders*."""
    p = os.path.normcase(str(Path(path).resolve()))
    for f in folders:
        root = os.path.normcase(str(Path(f).resolve()))
        if p == root or p.startswith(root.rstrip("\\/") + os.sep):
            return True
    return False


def time_offset_sec(start_sec: float, analysis_sample_rate: int) -> float:
    """Sample-aligned recording offset of engine time zero."""
    start = max(0.0, float(start_sec))
    return round(start * analysis_sample_rate) / float(analysis_sample_rate) if analysis_sample_rate else start
