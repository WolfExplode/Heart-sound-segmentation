"""Unified benchmark suite for the remade engine: Manual (all + held-out), CirCor unseen, PASCAL A+B.

Usage:
    python -m benchmarking.run_benchmark [--detector learned|heuristic] [--jobs 10] [--output PATH] [--baseline PATH]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
from pathlib import Path
import sys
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
    s1_centers,
    s2_centers,
    score_file,
    split_circor_recordings,
)
from benchmarking.split import (  # noqa: E402
    held_out_annotations,
    is_excluded,
    manual_pairs,
    unseen_source_annotations,
)
from pcg import annotation, audio  # noqa: E402
from pcg.engine import EngineConfig, run_analysis  # noqa: E402
from pcg.engine.defects import KIND_PLAUSIBILITY  # noqa: E402

_CFG: Optional[EngineConfig] = None


def _init_worker(cfg_dict: Dict[str, Any]) -> None:
    global _CFG
    _CFG = EngineConfig.from_dict(cfg_dict)
    logging.getLogger().setLevel(logging.ERROR)


def _failed_counts(gt: Dict[str, List[float]]) -> Dict[str, Any]:
    """Score an analysis that produced nothing: every reference beat is missed."""
    return {k: {str(t): v for t, v in score_file(ref, [], [], DEFAULT_TOLERANCES_SEC).items()} for k, ref in gt.items()}


def _eval_manual_one(task: Tuple[str, str, bool, bool]) -> Optional[Dict[str, Any]]:
    wav_s, ann_s, is_held_out, is_unseen_source = task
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
    res = run_analysis(sig, cfg)
    if not res.ok or res.timeline is None:
        return {
            "file": wav_path.name, "held_out": is_held_out, "unseen_source": is_unseen_source, "failed": True,
            "defects": {}, **_failed_counts({"s1": gt_s1, "s2": gt_s2}),
        }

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
        "unseen_source": is_unseen_source,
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
        return {"file": os.path.basename(wav_s), "failed": True, **_failed_counts({"s1": gt_s1, "s2": gt_s2})}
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
        return {"file": os.path.basename(wav_s), "group": group, "failed": True, **_failed_counts({"s1": gt_s1})}
    p_s1 = res.timeline.sound_centers_sec("S1").tolist()
    p_s2 = res.timeline.sound_centers_sec("S2").tolist()
    return {
        "file": os.path.basename(wav_s),
        "group": group,
        "failed": False,
        "s1": {str(k): v for k, v in score_file(gt_s1, p_s1, p_s2, DEFAULT_TOLERANCES_SEC).items()},
    }


def _pool(rows: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    """Pooled counts and scores, plus the per-file mean F1 that long recordings cannot dominate."""
    out: Dict[str, Dict[str, Any]] = {}
    for tol in ("0.06", "0.1"):
        tot = {"tp": 0, "fn": 0, "fp": 0, "flip": 0}
        per_file = []
        for r in rows:
            for k in tot:
                tot[k] += r[key][tol][k]
            per_file.append(derive_metrics(r[key][tol])["f1"])
        m = {k: round(v * 100, 3) for k, v in derive_metrics(tot).items()}
        out[tol] = {
            **tot, **m,
            "mean_file_f1": round(100.0 * sum(per_file) / len(per_file), 3) if per_file else 0.0,
            "worst_file_f1": round(100.0 * min(per_file), 3) if per_file else 0.0,
        }
    return out


def _cohort(rows: List[Dict[str, Any]], *keys: str) -> Dict[str, Any]:
    return {
        "files": len(rows),
        "failed": sum(1 for r in rows if r["failed"]),
        **{k: _pool(rows, k) for k in keys},
    }


def _run_pool(fn, tasks: List[Tuple], jobs: int, cfg_dict: Dict[str, Any], chunksize: int = 1) -> List[Dict[str, Any]]:
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(cfg_dict,)) as ex:
        return [r for r in ex.map(fn, tasks, chunksize=chunksize) if r is not None]


COHORT_TITLES = {
    "manual": "Manual, all (includes training files)",
    "manual_held_out": "Manual, held out",
    "manual_unseen_source": "Manual, held out, unseen source",
    "circor_unseen": "CirCor, unseen subjects",
    "pascal": "PASCAL A+B",
}


def print_table(results: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> None:
    print(f"\n=== Benchmark Results (detector={results['detector']}) ===")
    print(f"  {'':44s}{'files':>6s}{'pooled F1':>11s}{'file mean':>11s}{'worst':>8s}")
    for cohort, title in COHORT_TITLES.items():
        if cohort not in results:
            continue
        for sound in ("s1", "s2"):
            # The manual S2 labels were never checked by hand, so they are saved but not shown.
            if sound not in results[cohort] or (sound == "s2" and cohort.startswith("manual")):
                continue
            for tol, label in (("0.1", "@100ms"), ("0.06", "@60ms")):
                m = results[cohort][sound][tol]
                ref = ((base or {}).get(cohort) or {}).get(sound, {}).get(tol, {}).get("f1")
                delta = f"   {m['f1'] - ref:+.3f} vs baseline" if ref is not None else ""
                print(f"  {f'{title} {sound.upper()} {label}':44s}{results[cohort]['files']:6d}"
                      f"{m['f1']:11.3f}{m['mean_file_f1']:11.3f}{m['worst_file_f1']:8.1f}{delta}")
    failed = {k: v["failed"] for k, v in results.items() if isinstance(v, dict) and v.get("failed")}
    defects = dict(results["manual"]["defects"])
    flagged = defects.pop(KIND_PLAUSIBILITY, 0)
    print(f"  Structural defects (manual): {defects or 'none'}")
    print(f"  Recordings flagged by the BPM plausibility gate (manual): {flagged}")
    print(f"  Failed analyses (scored as all missed): {failed or 'none'}")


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

    every = manual_pairs(MANUAL_ROOT)
    held_out, unseen = held_out_annotations(every), unseen_source_annotations(every)
    # Longest first, so one long recording is not left running alone at the end.
    pairs = sorted((p for p in every if not is_excluded(p[1])), key=lambda p: -p[0].stat().st_size)
    rows = _run_pool(_eval_manual_one, [(str(w), str(a), a in held_out, a in unseen) for w, a in pairs], jobs, cfg_dict)
    defects: Dict[str, int] = {}
    for r in rows:
        for kind, n in r["defects"].items():
            defects[kind] = defects.get(kind, 0) + n
    results["manual"] = {**_cohort(rows, "s1", "s2"), "defects": defects}
    results["manual_held_out"] = _cohort([r for r in rows if r["held_out"]], "s1", "s2")
    results["manual_unseen_source"] = _cohort([r for r in rows if r["unseen_source"]], "s1", "s2")

    if include_circor and CIRCOR_TRAINING.is_dir():
        _, test_pairs = split_circor_recordings(CIRCOR_TRAINING)
        rows = _run_pool(_eval_circor_one, [(str(w), str(t)) for w, t in test_pairs], jobs, cfg_dict, 4)
        results["circor_unseen"] = _cohort(rows, "s1", "s2")

    if include_pascal and PASCAL_ROOT.is_dir():
        rows = _run_pool(_eval_pascal_one, [(g, str(p), s1) for g, p, s1 in load_pascal_tasks(PASCAL_ROOT)], jobs, cfg_dict, 4)
        results["pascal"] = _cohort(rows, "s1")

    base = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path is not None else None
    print_table(results, base)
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
