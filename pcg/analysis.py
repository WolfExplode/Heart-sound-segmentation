"""Analyses: saved results of running the engine on one Recording (`.analysis.zip`).

All timestamps are seconds on the Recording's clock. Staleness compares serialized
``EngineConfig`` parameters and the blake2b hash of ``pcg/engine/`` (``.py`` + ``.npz``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

from pcg import audio
from pcg.engine import DEFAULT_CONFIG, Defect, EngineConfig, EngineResult, PeakType, run_analysis
from pcg.present import (
    Trace,
    collect_traces,
    compute_gap_diagnostics,
    describe,
    explain_timeline,
    format_beat_reasoning,
    state_segments_from_timeline,
)

FORMAT_VERSION = 2
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENGINE_DIR = _REPO_ROOT / "pcg" / "engine"
_CONFIG_FILE = _ENGINE_DIR / "config.py"

# Engine code: earlier code that gives the same results, so that Analyses made with it are not stale.
# Add an entry only after comparing both on many recordings. An engine that is not listed has no equals.
_SAME_RESULTS: Dict[str, Tuple[str, ...]] = {
    "a40f86a4b35d504612f97978": ("1c164d41eb458f982c25b932",),  # speed only: HRV differs by less than 1 part in 10^11
}
CUTS_CHANGED = "cuts were added, moved or removed"
RUN_SETTING_KEYS = ("signal.analysis_start_sec", "analysis_start_sec")
ProgressFn = Callable[[str], None]


@dataclass
class Peaks:
    """Every Peak and Beat together with its final covering state."""

    time: np.ndarray
    amp: np.ndarray
    label: List[str]
    state: List[str]
    final_s1: np.ndarray
    s1_score: np.ndarray
    s2_score: np.ndarray
    noise_score: np.ndarray
    reasoning: List[List[str]]

    def __len__(self) -> int:
        return len(self.time)

    def kind(self) -> np.ndarray:
        out = np.full(len(self.label), "noise", dtype=object)
        for i, lab in enumerate(self.label):
            k = PeakType.kind_of(lab)
            if k in ("S1", "S2"):
                out[i] = k
        return out


@dataclass
class States:
    """Final canonical state timeline spans."""

    start: np.ndarray
    end: np.ndarray
    state: List[str]
    source: List[str]
    reasoning: List[List[str]]

    def __len__(self) -> int:
        return len(self.start)


@dataclass
class Analysis:
    fingerprint: str
    channel: str
    recording_name: str
    created: str
    params: Dict[str, Any]
    run_settings: Dict[str, Any]
    code_fingerprint: str
    algorithm_used: str
    algorithm_switch_reason: Optional[str]
    sample_rate: int
    duration_sec: float
    time_offset_sec: float
    summary: Dict[str, Any]
    peaks: Peaks
    states: States
    traces: List[Trace]
    defects: List[Defect]
    stale_reasons: List[str] = field(default_factory=list)

    def trace(self, name: str) -> Optional[Trace]:
        return next((t for t in self.traces if t.name == name), None)

    @property
    def is_stale(self) -> bool:
        return bool(self.stale_reasons)

    @property
    def cuts(self) -> Tuple[float, ...]:
        """Seconds at which this run took the recording to be not continuous."""
        return tuple(self.run_settings.get("cuts") or ())

    def compare_cuts(self, cuts: Sequence[float]) -> None:
        """Mark this Analysis stale if it was not made with *cuts*, those of the Annotation."""
        self.stale_reasons = [r for r in self.stale_reasons if r != CUTS_CHANGED]
        if self.cuts != tuple(cuts):
            self.stale_reasons.append(CUTS_CHANGED)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=_json_default))


def code_fingerprint(engine_dir: Optional[Path] = None) -> str:
    """Blake2b hash of engine source and bundled `.npz` weights (excluding `config.py`)."""
    h = hashlib.blake2b(digest_size=12)
    root = Path(engine_dir) if engine_dir is not None else _ENGINE_DIR
    rel_base = _REPO_ROOT if engine_dir is None else root
    cfg_file = root / "config.py"
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p != cfg_file and "__pycache__" not in p.parts and p.suffix in (".py", ".npz")
    )
    for p in files:
        h.update(p.relative_to(rel_base).as_posix().encode("utf-8"))
        raw = p.read_bytes()
        h.update(raw.replace(b"\r\n", b"\n") if p.suffix == ".py" else raw)
    return h.hexdigest()


def current_config() -> EngineConfig:
    """Re-read ``DEFAULT_CONFIG`` from disk so live config edits trigger staleness."""
    ns = runpy.run_path(str(_CONFIG_FILE))
    return EngineConfig.from_dict(ns["DEFAULT_CONFIG"].to_dict())


def current_config_params() -> Dict[str, Any]:
    return current_config().to_dict()


def effective_config(
    run_settings: Optional[Dict[str, Any]] = None,
    base: Optional[EngineConfig] = None,
) -> EngineConfig:
    params = (base or current_config()).to_dict()
    for k, v in (run_settings or {}).items():
        if k in RUN_SETTING_KEYS:
            params["signal.analysis_start_sec"] = float(v)
    return EngineConfig.from_dict(params)


def stale_reasons(
    analysis: Analysis,
    config_params: Optional[Dict[str, Any]] = None,
    code_fp: Optional[str] = None,
) -> List[str]:
    reasons: List[str] = []
    base_cfg = EngineConfig.from_dict(config_params) if config_params is not None else current_config()
    now = _jsonable(effective_config(analysis.run_settings, base_cfg).to_dict())
    then = analysis.params
    changed = sorted(k for k in set(now) | set(then) if now.get(k) != then.get(k))
    if changed:
        shown = ", ".join(changed[:6]) + (f" (+{len(changed) - 6} more)" if len(changed) > 6 else "")
        reasons.append(f"parameters changed: {shown}")
    code = code_fp or code_fingerprint()
    if analysis.code_fingerprint not in (code, *_SAME_RESULTS.get(code, ())):
        reasons.append("engine code or model weights changed")
    return reasons


def _covering_states(samples: np.ndarray, segs: List[Dict[str, Any]]) -> List[str]:
    out = [""] * len(samples)
    order = np.argsort(samples)
    j = 0
    active: List[Dict[str, Any]] = []
    for k in order:
        s = int(samples[k])
        while j < len(segs) and segs[j]["start_sample"] <= s:
            active.append(segs[j])
            j += 1
        active = [a for a in active if a["end_sample"] > s]
        if active:
            out[k] = active[-1]["state"]
    return out


def _peaks_from_engine(result: EngineResult, segs: List[Dict[str, Any]], offset: float) -> Peaks:
    sr = float(result.sample_rate)
    env = result.signal.envelope
    attrs = result.attributions
    idx_set = {int(i) for i in attrs} | {int(i) for i in result.s1_peaks.tolist()}
    idx = np.array(sorted(i for i in idx_set if 0 <= i < len(env)), dtype=np.int64)
    final_s1_set = {int(i) for i in result.s1_peaks.tolist()}
    labels: List[str] = []
    reasoning: List[List[str]] = []
    scores = np.full((len(idx), 3), np.nan, dtype=np.float64)

    for k, sample in enumerate(idx.tolist()):
        entry = attrs.get(sample)
        if entry is not None:
            labels.append(entry.label)
            reasoning.append(format_beat_reasoning(entry))
            scores[k] = [entry.s1_prob, entry.s2_prob, entry.noise_prob]
        else:
            labels.append("S1 (final)" if sample in final_s1_set else "Unclassified")
            reasoning.append([])

    return Peaks(
        time=idx / sr + offset,
        amp=env[idx].astype(np.float64) if len(idx) else np.empty(0, dtype=np.float64),
        label=labels,
        state=_covering_states(idx, segs),
        final_s1=np.array([i in final_s1_set for i in idx.tolist()], dtype=bool),
        s1_score=scores[:, 0],
        s2_score=scores[:, 1],
        noise_score=scores[:, 2],
        reasoning=reasoning,
    )


def _summary(result: EngineResult) -> Dict[str, Any]:
    hrv_raw = result.metrics.hrv_summary if result.metrics is not None else {}
    hrv = {
        k: float(v)
        for k, v in hrv_raw.items()
        if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)
    }
    return _jsonable({
        "bpm": result.bpm_summary,
        "hrv": hrv,
        "gate": result.quality.to_dict(),
        "peak_bpm_time_sec": result.peak_bpm_time_sec,
        "recovery_end_time_sec": result.recovery_end_time_sec,
        "n_final_s1": int(len(result.s1_peaks)),
    })


def build(
    recording_path: os.PathLike | str,
    *,
    fingerprint: str,
    channel: str = audio.CHANNEL_MIXED,
    run_settings: Optional[Dict[str, Any]] = None,
    config: Optional[EngineConfig] = None,
    progress: Optional[ProgressFn] = None,
    cuts: Sequence[float] = (),
    decoded: Optional[audio.Audio] = None,
) -> List[Analysis]:
    """Decode *recording_path* once via ``pcg.audio`` and build one ``Analysis`` per channel.

    The stretches between *cuts* (seconds) are analyzed as separate recordings. *decoded* is the audio, if at hand.
    """
    clean_run = {}
    if run_settings:
        for k in RUN_SETTING_KEYS:
            if k in run_settings:
                clean_run["analysis_start_sec"] = float(run_settings[k])

    cfg = effective_config(clean_run, config or current_config())
    if len(cuts):
        clean_run["cuts"] = sorted(float(t) for t in cuts)
    code_fp = code_fingerprint()
    path = Path(recording_path)
    dur = audio.duration_sec(path)
    out: List[Analysis] = []

    for ch, signal_in in audio.engine_signals(path, channel, decoded):
        def _prog(msg: str, _ch=ch) -> None:
            if progress:
                progress(msg if _ch == audio.CHANNEL_MIXED else f"[{_ch}] {msg}")

        res = run_analysis(signal_in, cfg, cuts=clean_run.get("cuts", ()), progress_callback=_prog)
        offset = audio.time_offset_sec(cfg.signal.analysis_start_sec, res.sample_rate)
        raw_spans = res.timeline.spans if res.timeline is not None else ()
        span_reasons = explain_timeline(res, cfg.timeline)
        segs = state_segments_from_timeline(raw_spans, res.sample_rate, span_reasons)
        gap_diag = compute_gap_diagnostics(res, timeline_cfg=cfg.timeline)
        traces = collect_traces(res, cfg, gap_diagnostics=gap_diag)

        states = States(
            start=np.array([s["start"] for s in segs], dtype=np.float64) + offset,
            end=np.array([s["end"] for s in segs], dtype=np.float64) + offset,
            state=[s["state"] for s in segs],
            source=[s["rebuild_source"] for s in segs],
            reasoning=[s["reasoning"] for s in segs],
        )
        out.append(Analysis(
            fingerprint=fingerprint,
            channel=ch,
            recording_name=path.name,
            created=_dt.datetime.now().isoformat(timespec="seconds"),
            params=_jsonable(cfg.to_dict()),
            run_settings=_jsonable(clean_run),
            code_fingerprint=code_fp,
            algorithm_used=res.detector_used,
            algorithm_switch_reason=None,
            sample_rate=int(res.sample_rate),
            duration_sec=dur if dur else res.duration_sec + offset,
            time_offset_sec=offset,
            summary=_summary(res),
            peaks=_peaks_from_engine(res, segs, offset),
            states=states,
            traces=[t.shifted(offset) for t in traces],
            defects=[d.shifted(offset) for d in res.defects],
        ))
    return out


class _ArrayWriter:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        self.n = 0

    def __call__(self, arr: Optional[np.ndarray], dtype=None) -> Optional[str]:
        if arr is None:
            return None
        a = np.asarray(arr, dtype=dtype) if dtype else np.asarray(arr)
        name = f"arrays/{self.n}.npy"
        self.n += 1
        buf = io.BytesIO()
        np.save(buf, a, allow_pickle=False)
        self.zf.writestr(zipfile.ZipInfo(name), buf.getvalue(), compress_type=zipfile.ZIP_STORED)
        return name


def save(analysis: Analysis, path: os.PathLike | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w") as zf:
            put = _ArrayWriter(zf)
            p, s = analysis.peaks, analysis.states
            manifest = {
                "format": FORMAT_VERSION,
                "fingerprint": analysis.fingerprint,
                "channel": analysis.channel,
                "recording_name": analysis.recording_name,
                "created": analysis.created,
                "params": analysis.params,
                "run_settings": analysis.run_settings,
                "code_fingerprint": analysis.code_fingerprint,
                "algorithm_used": analysis.algorithm_used,
                "algorithm_switch_reason": analysis.algorithm_switch_reason,
                "sample_rate": analysis.sample_rate,
                "duration_sec": analysis.duration_sec,
                "time_offset_sec": analysis.time_offset_sec,
                "summary": analysis.summary,
                "peaks": {
                    "time": put(p.time, np.float64), "amp": put(p.amp, np.float64),
                    "final_s1": put(p.final_s1, np.bool_), "s1_score": put(p.s1_score, np.float32),
                    "s2_score": put(p.s2_score, np.float32), "noise_score": put(p.noise_score, np.float32),
                    "label": p.label, "state": p.state, "reasoning": p.reasoning,
                },
                "states": {
                    "start": put(s.start, np.float64), "end": put(s.end, np.float64),
                    "state": s.state, "source": s.source, "reasoning": s.reasoning,
                },
                "traces": [
                    {
                        "name": t.name, "group": t.group, "lane": t.lane, "kind": t.kind, "unit": t.unit,
                        "role": t.role, "estimate": t.estimate, "visible": t.visible, "t0": t.t0, "dt": t.dt, "text": t.text,
                        "x": None if t.uniform else put(t.x, np.float64),
                        "y": put(t.y, np.float32 if t.uniform else np.float64),
                        "x_end": put(t.x_end, np.float64),
                    }
                    for t in analysis.traces
                ],
                "defects": [
                    {"kind": d.kind, "start": d.start, "end": d.end, "message": d.message} for d in analysis.defects
                ],
            }
            zf.writestr("manifest.json", json.dumps(_jsonable(manifest), ensure_ascii=False),
                        compress_type=zipfile.ZIP_DEFLATED)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load(path: os.PathLike | str) -> Analysis:
    with zipfile.ZipFile(path) as zf:
        m = json.loads(zf.read("manifest.json").decode("utf-8"))
        if m.get("format") not in (1, FORMAT_VERSION):
            raise ValueError(f"{Path(path).name}: unsupported Analysis format {m.get('format')}")

        def _arr(ref: Optional[str]) -> Optional[np.ndarray]:
            if ref is None:
                return None
            with zf.open(ref) as f:
                return np.load(io.BytesIO(f.read()), allow_pickle=False)

        p, s = m["peaks"], m["states"]
        peaks = Peaks(
            time=_arr(p["time"]), amp=_arr(p["amp"]), label=p["label"], state=p["state"],
            final_s1=_arr(p["final_s1"]), s1_score=_arr(p["s1_score"]), s2_score=_arr(p["s2_score"]),
            noise_score=_arr(p["noise_score"]), reasoning=p["reasoning"],
        )
        states = States(
            start=_arr(s["start"]), end=_arr(s["end"]), state=s["state"], source=s["source"],
            reasoning=s["reasoning"],
        )
        traces = [
            Trace(
                name=t["name"], group=t["group"], lane=t["lane"], kind=t["kind"], unit=t["unit"],
                role=t.get("role", ""), estimate=t.get("estimate", False), visible=t["visible"],
                t0=t["t0"], dt=t["dt"], text=t["text"],
                x=_arr(t["x"]) if t["x"] else [], y=_arr(t["y"]), x_end=_arr(t["x_end"]),
            )
            for t in m["traces"]
        ]
    return Analysis(
        fingerprint=m["fingerprint"], channel=m["channel"], recording_name=m["recording_name"],
        created=m["created"], params=m["params"], run_settings=m["run_settings"],
        code_fingerprint=m["code_fingerprint"],
        algorithm_used=m["algorithm_used"], algorithm_switch_reason=m.get("algorithm_switch_reason"),
        sample_rate=m["sample_rate"], duration_sec=m["duration_sec"], time_offset_sec=m["time_offset_sec"],
        summary=m["summary"], peaks=peaks, states=states, traces=traces,
        defects=[Defect(d["kind"], d["start"], d["end"], d["message"]) for d in m["defects"]],
    )


def source_root() -> Optional[Path]:
    return _REPO_ROOT if (_REPO_ROOT / "pyproject.toml").is_file() else None


def default_library_dir() -> Path:
    env = os.environ.get("PCG_LIBRARY")
    return Path(env) if env else (source_root() or Path.home() / ".pcg") / "library"


class Library:
    """App-managed folder of Analyses keyed by Recording audio fingerprint."""

    def __init__(self, root: Optional[os.PathLike | str] = None):
        self.root = Path(root) if root else default_library_dir()
        self.fingerprints = audio.FingerprintCache(self.root / "fingerprints.json")

    def path_for(self, fingerprint: str, channel: str = audio.CHANNEL_MIXED) -> Path:
        suffix = "" if channel == audio.CHANNEL_MIXED else f"-{channel}"
        return self.root / f"{fingerprint}{suffix}.analysis.zip"

    def save(self, analysis: Analysis) -> Path:
        path = self.path_for(analysis.fingerprint, analysis.channel)
        save(analysis, path)
        return path

    def find(self, fingerprint: str) -> List[Path]:
        hits = list(self.root.glob(f"{fingerprint}*.analysis.zip"))
        return sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)

    def latest(self, fingerprint: str, channel: Optional[str] = None) -> Optional[Path]:
        if channel is not None:
            p = self.path_for(fingerprint, channel)
            return p if p.exists() else None
        hits = self.find(fingerprint)
        return hits[0] if hits else None

    def open(self, path: os.PathLike | str) -> Analysis:
        a = load(path)
        a.stale_reasons = stale_reasons(a)
        return a


def peak_reasoning_text(analysis: Analysis, i: int) -> List[str]:
    p = analysis.peaks
    lines = [
        f"{p.label[i]} at {p.time[i]:.3f}s (amp {p.amp[i]:.4g})",
        f"final state: {p.state[i] or '-'}{'  [final S1]' if p.final_s1[i] else ''}",
    ]
    if np.isfinite(p.s1_score[i]):
        lines.append(f"scores S1 {p.s1_score[i]:.2f}  S2 {p.s2_score[i]:.2f}  noise {p.noise_score[i]:.2f}")
    return lines + list(p.reasoning[i])


__all__ = [
    "Analysis", "DEFAULT_CONFIG", "Library", "Peaks", "States", "build", "code_fingerprint",
    "current_config", "current_config_params", "describe", "effective_config", "load",
    "peak_reasoning_text", "save", "source_root", "stale_reasons",
]
