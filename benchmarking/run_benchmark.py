"""Unified benchmark suite for the remade engine: Manual (all + held-out), CirCor unseen, PASCAL A+B.

Usage:
    python -m benchmarking.run_benchmark [--detector learned|heuristic] [--jobs 10] [--baseline PATH]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from benchmarking.datasets import CIRCOR_TRAINING, MANUAL_ROOT, PASCAL_ROOT  # noqa: E402
from benchmarking.scoring import (  # noqa: E402
    DEFAULT_TOLERANCES_SEC,
    derive_metrics,
    filter_to_windows,
    labeled_windows,
    load_circor_tsv,
    load_pascal_tasks,
    manual_held_out_set,
    s1_centers,
    s2_centers,
    score_file,
    split_circor_recordings,
)
from pcg import annotation, audio  # noqa: E402
from pcg.engine import EngineConfig, run_analysis  # noqa: E402

_CFG: Optional[EngineConfig] = None


def _init_worker(cfg_dict: Dict[str, Any]) -> None:
    global _CFG
    _CFG = EngineConfig.from_dict(cfg_dict)
    logging.getLogger().setLevel(logging.ERROR)


def _extract_start_bpm(wav_path: Path) -> Optional[float]:
    m = re.search(r"\[(\d+),\d+-\d+bpm\]", wav_path.name, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)bpm", wav_path.name, re.IGNORECASE)
    return float(m.group(1)) if m else None


def collect_manual_pairs(root: Path) -> List[Tuple[Path, Path]]:
    out: List[Tuple[Path, Path]] = []
    for ann_path in sorted(root.rglob(f"*{annotation.SUFFIX}")):
        stem = ann_path.name[: -len(annotation.SUFFIX)]
        audio_files = [p for p in ann_path.parent.iterdir() if audio.is_audio_file(p)]
        named = [p for p in audio_files if p.stem == stem]
        if named:
            out.append((named[0], ann_path))
            continue
        try:
            fp = annotation.load(ann_path).fingerprint
        except Exception:
            continue
        for p in audio_files:
            try:
                if audio.fingerprint(p) == fp:
                    out.append((p, ann_path))
                    break
            except Exception:
                continue
    return out


def _eval_manual_one(task: Tuple[str, str, bool]) -> Optional[Dict[str, Any]]:
    wav_s, ann_s, is_held_out = task
    wav_path, ann_path = Path(wav_s), Path(ann_s)
    ann = annotation.load(ann_path)
    derived = annotation.derived_states(ann.spans)
    if not derived:
        return None
    gt_s1 = [s.center for s in ann.spans if s.kind == annotation.S1]
    gt_s2 = [s.center for s in ann.spans if s.kind == annotation.S2]
    scored_windows = [(s - 0.05, e + 0.05) for s, e, st in derived if st != "noisy"]

    cfg = _CFG or EngineConfig()
    sig = audio.load_signal(wav_path)
    hint = _extract_start_bpm(wav_path)
    res = run_analysis(sig, cfg, start_bpm_hint=hint)
    if not res.ok or res.timeline is None:
        return {"file": wav_path.name, "held_out": is_held_out, "failed": True}

    p_s1 = filter_to_windows(res.timeline.sound_centers_sec("S1").tolist(), scored_windows)
    p_s2 = filter_to_windows(res.timeline.sound_centers_sec("S2").tolist(), scored_windows)
    s1_c = score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC)
    s2_c = score_file(gt_s2, p_s2, p_s1, DEFAULT_TOLERANCES_SEC)

    defects: Dict[str, int] = {}
    for d in res.defects:
        defects[d.kind] = defects.get(d.kind, 0) + 1

    return {
        "file": wav_path.name,
        "held_out": is_held_out,
        "failed": False,
        "s1": {str(k): v for k, v in s1_c.items()},
        "s2": {str(k): v for k, v in s2_c.items()},
        "defects": defects,
    }


def _eval_circor_one(task: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    wav_s, tsv_s = task
    gt_spans = load_circor_tsv(tsv_s)
    gt_s1, gt_s2 = s1_centers(gt_spans), s2_centers(gt_spans)
    if not gt_s1:
        return None
    windows = labeled_windows(gt_spans)
    cfg = _CFG or EngineConfig()
    res = run_analysis(audio.load_signal(wav_s), cfg)
    if not res.ok or res.timeline is None:
        return {"file": os.path.basename(wav_s), "failed": True}
    p_s1 = filter_to_windows(res.timeline.sound_centers_sec("S1").tolist(), windows)
    p_s2 = filter_to_windows(res.timeline.sound_centers_sec("S2").tolist(), windows)
    return {
        "file": os.path.basename(wav_s),
        "failed": False,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
        "s2": {str(k): v for k, v in score_file(gt_s2, p_s2, p_s1, DEFAULT_TOLERANCES_SEC).items()},
    }


def _eval_pascal_one(task: Tuple[str, str, List[float]]) -> Optional[Dict[str, Any]]:
    group, wav_s, gt_s1 = task
    cfg = _CFG or EngineConfig()
    res = run_analysis(audio.load_signal(wav_s), cfg)
    if not res.ok or res.timeline is None:
        return {"file": os.path.basename(wav_s), "group": group, "failed": True}
    p_s1 = res.timeline.sound_centers_sec("S1").tolist()
    p_s2 = res.timeline.sound_centers_sec("S2").tolist()
    return {
        "file": os.path.basename(wav_s),
        "group": group,
        "failed": False,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
    }


def _pool(rows: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for tol in ("0.06", "0.1"):
        tot = {"tp": 0, "fn": 0, "fp": 0, "flip": 0}
        for r in rows:
            if r.get("failed"):
                continue
            for k in tot:
                tot[k] += r[key][tol][k]
        m = derive_metrics(tot)
        out[tol] = {**tot, **{k: round(v * 100, 3) for k, v in m.items()}}
    return out


def run_suite(
    cfg: EngineConfig,
    *,
    jobs: int = 10,
    include_circor: bool = True,
    include_pascal: bool = True,
    baseline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg_dict = cfg.to_dict()
    results: Dict[str, Any] = {"detector": cfg.detector}

    # 1. Manual corpus
    pairs = collect_manual_pairs(MANUAL_ROOT)
    held_out = manual_held_out_set([ann for _, ann in pairs])
    m_tasks = [(str(w), str(a), a in held_out) for w, a in pairs]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
        m_rows = [r for r in ex.map(_eval_manual_one, m_tasks) if r is not None]
    m_wall = time.perf_counter() - t0
    defects: Dict[str, int] = {}
    for r in m_rows:
        if not r["failed"]:
            for dk, dv in r["defects"].items():
                defects[dk] = defects.get(dk, 0) + dv
    held_rows = [r for r in m_rows if r["held_out"]]
    results["manual"] = {
        "wall_sec": round(m_wall, 1),
        "files": sum(1 for r in m_rows if not r["failed"]),
        "failed": sum(1 for r in m_rows if r["failed"]),
        "s1": _pool(m_rows, "s1"),
        "s2": _pool(m_rows, "s2"),
        "defects": defects,
    }
    results["manual_held_out"] = {
        "files": sum(1 for r in held_rows if not r["failed"]),
        "failed": sum(1 for r in held_rows if r["failed"]),
        "s1": _pool(held_rows, "s1"),
        "s2": _pool(held_rows, "s2"),
    }

    # 2. CirCor unseen subjects
    if include_circor and CIRCOR_TRAINING.is_dir():
        _, test_pairs = split_circor_recordings(CIRCOR_TRAINING)
        c_tasks = [(str(w), str(t)) for w, t in test_pairs]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
            c_rows = [r for r in ex.map(_eval_circor_one, c_tasks, chunksize=4) if r is not None]
        c_wall = time.perf_counter() - t0
        results["circor_unseen"] = {
            "wall_sec": round(c_wall, 1),
            "files": sum(1 for r in c_rows if not r["failed"]),
            "failed": sum(1 for r in c_rows if r["failed"]),
            "s1": _pool(c_rows, "s1"),
            "s2": _pool(c_rows, "s2"),
        }

    # 3. PASCAL A+B
    if include_pascal and PASCAL_ROOT.is_dir():
        p_tasks = [(g, str(p), s1) for g, p, s1 in load_pascal_tasks(PASCAL_ROOT)]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
            p_rows = [r for r in ex.map(_eval_pascal_one, p_tasks, chunksize=4) if r is not None]
        p_wall = time.perf_counter() - t0
        results["pascal"] = {
            "wall_sec": round(p_wall, 1),
            "files": sum(1 for r in p_rows if not r["failed"]),
            "failed": sum(1 for r in p_rows if r["failed"]),
            "s1": _pool(p_rows, "s1"),
        }

    # Print formatted comparison table
    base = json.loads(baseline_path.read_text(encoding="utf-8")) if (baseline_path and baseline_path.is_file()) else None
    print(f"\n=== Benchmark Results (detector={cfg.detector}) ===")
    rows_tbl = [
        ("Manual (107) S1 @100ms", results["manual"]["s1"]["0.1"]["f1"], base["manual"]["s1"]["0.1"]["f1"] if base else None),
        ("Manual (107) S1 @60ms", results["manual"]["s1"]["0.06"]["f1"], base["manual"]["s1"]["0.06"]["f1"] if base else None),
        ("Manual (107) S2 @100ms", results["manual"]["s2"]["0.1"]["f1"], base["manual"]["s2"]["0.1"]["f1"] if base else None),
        ("Manual Held-Out S1 @100ms", results["manual_held_out"]["s1"]["0.1"]["f1"], None),
        ("Manual Held-Out S1 @60ms", results["manual_held_out"]["s1"]["0.06"]["f1"], None),
    ]
    if "circor_unseen" in results:
        rows_tbl.extend([
            ("CirCor Unseen (862) S1 @100ms", results["circor_unseen"]["s1"]["0.1"]["f1"], base["circor_unseen"]["s1"]["0.1"]["f1"] if base else None),
            ("CirCor Unseen (862) S1 @60ms", results["circor_unseen"]["s1"]["0.06"]["f1"], base["circor_unseen"]["s1"]["0.06"]["f1"] if base else None),
            ("CirCor Unseen (862) S2 @100ms", results["circor_unseen"]["s2"]["0.1"]["f1"], base["circor_unseen"]["s2"]["0.1"]["f1"] if base else None),
            ("CirCor Unseen (862) S2 @60ms", results["circor_unseen"]["s2"]["0.06"]["f1"], base["circor_unseen"]["s2"]["0.06"]["f1"] if base else None),
        ])
    if "pascal" in results:
        rows_tbl.extend([
            ("PASCAL A+B (105) S1 @100ms", results["pascal"]["s1"]["0.1"]["f1"], base["pascal"]["s1"]["0.1"]["f1"] if base else None),
            ("PASCAL A+B (105) S1 @60ms", results["pascal"]["s1"]["0.06"]["f1"], base["pascal"]["s1"]["0.06"]["f1"] if base else None),
        ])
    for label, val, ref in rows_tbl:
        if ref is not None:
            pct = 100.0 * val / ref if ref > 0 else 0.0
            print(f"  {label:32s}  {val:6.3f}%   (baseline {ref:6.3f}% -> {pct:6.2f}% of baseline)")
        else:
            print(f"  {label:32s}  {val:6.3f}%")
    print(f"  Manual wall time : {results['manual']['wall_sec']}s  defects={results['manual']['defects']}")
    if "circor_unseen" in results:
        print(f"  CirCor wall time : {results['circor_unseen']['wall_sec']}s")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark the remade PCG engine.")
    ap.add_argument("--detector", choices=("learned", "heuristic"), default="learned")
    ap.add_argument("--jobs", "-j", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--no-circor", action="store_true")
    ap.add_argument("--no-pascal", action="store_true")
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    cfg = EngineConfig(detector=args.detector)
    res = run_suite(
        cfg,
        jobs=args.jobs,
        include_circor=not args.no_circor,
        include_pascal=not args.no_pascal,
        baseline_path=args.baseline,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
